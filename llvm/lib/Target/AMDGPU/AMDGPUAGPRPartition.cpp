//===- AMDGPUAGPRPartition.cpp - Split vector values into VGPRs and AGPRs -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// gfx90a+ has one 512-register vector file per wave: up to 256 arch VGPRs
/// and up to 256 AGPRs. Only MFMAs (C/D, and A/B as AV operands), loads,
/// stores and copies can use AGPRs; other VALU instructions need arch VGPRs.
/// ISel selects MFMAs in the VGPR form (C/D in arch VGPRs). A schedule may
/// treat the file as 512 vector registers; this pass, after scheduling and
/// before register allocation, then splits the values between the two files
/// from the register pressure of the final order.
///
/// 0. Fixed registers. Values the user holds in named registers (COPYs to
///    and from physical AGPRs, or arch VGPRs of a kernel other than live-ins)
///    count as taken in the pressure below.
/// 1. Webs. Union-find over virtual registers joined by MFMA C<->D and by
///    full-width copies, except copies from a value copied whole into several
///    registers (a shared initial value): each of those starts its own web,
///    so independent accumulator tiles stay separate webs. Candidates are the webs with an MFMA result (moving
///    one switches its MFMAs to the AGPR form) and, with
///    -amdgpu-agpr-partition-operands (default on), the webs of MFMA A/B
///    operands (AV operands in either form).
/// 2. Cost. Each def or use of a web register that cannot take an AGPR
///    operand (a VALU convert of the result, for example) needs a copy to or
///    from an arch VGPR: dwords x block frequency. MFMA C/D of the web, MFMA
///    A/B, AV memory operands and copies inside the web are free, so a value
///    loaded only for MFMAs moves for nothing. Inline asm: not movable.
/// 3. Pressure. Arch VGPR and AGPR dwords live at every instruction, from the
///    live intervals (subranges by lanes; AV classes count as arch VGPRs).
///    Excess(p) = VGPR(p) - (arch VGPR budget - margin).
/// 4. Choice (greedy weighted cover). While some instruction is over budget,
///    move the web with the largest sum over p of min(web(p), Excess(p)),
///    divided by 1 + cost, that fits the AGPR budget everywhere. Stop when
///    every instruction is within budget. -amdgpu-agpr-partition-free also
///    moves every web with no copy in a loop, -amdgpu-agpr-partition-all
///    every movable web that fits.
/// 5. Pin and apply. Every register of a moved web gets the class-only pin
///    "a": the AGPR class and MachineRegisterInfo::setPinHint with no
///    register, which is what !llvm.pin.register !{!"a"} gives at selection.
///    applyAGPRPins then makes the instructions agree: AGPR-form MFMAs for
///    moved results, copies at operands that cannot hold an AGPR, live
///    intervals recomputed. The allocator picks the register numbers.
///
/// The user's pins come first: a web with a value pinned to a VGPR, or to the
/// VGPR file, stays; a web with a value pinned to an AGPR that ISel could not
/// meet moves before the greedy cover if it fits. The pass also runs where the
/// user pinned some values, and pins further webs only where pressure is
/// still over budget.
///
/// With LLVM's GCN scheduler, -amdgpu-agpr-partition-presched also decides at
/// the start of GCNScheduleDAGMILive::finalizeSchedule, before stages that
/// read the pressure of VGPR-form accumulators as arch VGPR pressure.
///
/// Off unless -amdgpu-agpr-partition.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUAGPRPartition.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "SIRegisterInfo.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-agpr-partition-pass"

static cl::opt<bool> EnableAGPRPartition(
    "amdgpu-agpr-partition",
    cl::desc("After scheduling, move MFMA accumulators (VGPR form) to AGPRs "
             "where the arch VGPR pressure needs it"),
    cl::init(false), cl::Hidden);

static cl::opt<unsigned> PartitionMargin(
    "amdgpu-agpr-partition-margin",
    cl::desc("Arch VGPR headroom (dwords) to keep below the budget"),
    cl::init(8), cl::Hidden);

static cl::opt<bool> PartitionOperands(
    "amdgpu-agpr-partition-operands",
    cl::desc("Also consider MFMA A/B operand values (AV operands) for the "
             "AGPR file, not only accumulators"),
    cl::init(true), cl::Hidden);

static cl::opt<bool> PartitionAll(
    "amdgpu-agpr-partition-all",
    cl::desc("Move every movable accumulator web that fits the AGPR budget"),
    cl::init(false), cl::Hidden);

static cl::opt<bool> PartitionFree(
    "amdgpu-agpr-partition-free",
    cl::desc("Also move every web that needs no copy inside a loop (its MFMAs "
             "then read C from the AGPR file, not the arch VGPR ports)"),
    cl::init(false), cl::Hidden);

static cl::opt<bool> PartitionPreSched(
    "amdgpu-agpr-partition-presched",
    cl::desc("Also decide at the start of the GCN scheduler (before its "
             "stages read register pressure); off: only before RA"),
    cl::init(false), cl::Hidden);

static cl::opt<bool> PartitionExitSplit(
    "amdgpu-agpr-partition-exit-split",
    cl::desc("Give MFMA values a new register after a loop, so the part of a "
             "web after the loop is decided on its own"),
    cl::init(true), cl::Hidden);

static cl::opt<bool> PartitionReport(
    "amdgpu-agpr-partition-report",
    cl::desc("Print the web decisions to stderr"), cl::init(false), cl::Hidden);

void AMDGPU::VectorBankPressure::collect(const MachineFunction &MF,
                                         const LiveIntervals &LIS,
                                         unsigned NumBanks,
                                         function_ref<bool(Register)> Take) {
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const SIRegisterInfo *TRI =
      MF.getSubtarget<GCNSubtarget>().getRegisterInfo();
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB)
      if (!MI.isDebugInstr()) {
        SlotIndex I = LIS.getInstructionIndex(MI);
        Slots.push_back(I.getRegSlot());
      }
  unsigned N = Slots.size();
  Press.resize(NumBanks);
  for (auto &P : Press)
    P.assign(N + 1, 0);
  auto Idx = [&](SlotIndex S) {
    return unsigned(std::lower_bound(Slots.begin(), Slots.end(), S) -
                    Slots.begin());
  };
  // The instructions [A, E) a segment counts at; none if A == E.
  auto Range = [&](const LiveRange::Segment &S) {
    return std::make_pair(Idx(S.start), Idx(S.end));
  };
  for (unsigned VI = 0, VE = MRI.getNumVirtRegs(); VI != VE; ++VI) {
    Register V = Register::index2VirtReg(VI);
    if (MRI.reg_nodbg_empty(V) || !Take(V) || !LIS.hasInterval(V))
      continue;
    unsigned Size = TRI->getRegSizeInBits(*MRI.getRegClass(V)) / 32;
    auto &R = Live[V];
    const LiveInterval &LI = LIS.getInterval(V);
    if (LI.hasSubRanges()) {
      for (const LiveInterval::SubRange &SR : LI.subranges()) {
        unsigned Sz = SIRegisterInfo::getNumCoveredRegs(SR.LaneMask);
        for (const LiveRange::Segment &S : SR)
          if (auto [A, E] = Range(S); A < E)
            R.push_back({A, E, Sz});
      }
    } else {
      for (const LiveRange::Segment &S : LI)
        if (auto [A, E] = Range(S); A < E)
          R.push_back({A, E, Size});
    }
  }
}

bool AMDGPU::VectorBankPressure::fits(Register R, unsigned B,
                                      unsigned Cap) const {
  auto It = Live.find(R);
  if (It == Live.end())
    return true;
  for (const LiveSeg &L : It->second)
    for (unsigned I = L.A; I < L.E; ++I)
      if (Press[B][I] + L.Sz > Cap)
        return false;
  return true;
}

void AMDGPU::VectorBankPressure::place(Register R, unsigned B, int Sign) {
  auto It = Live.find(R);
  if (It == Live.end())
    return;
  for (const LiveSeg &L : It->second)
    for (unsigned I = L.A; I < L.E; ++I)
      Press[B][I] += Sign * int(L.Sz);
}

std::vector<unsigned> AMDGPU::VectorBankPressure::profile(Register R) const {
  std::vector<unsigned> P(numPoints(), 0);
  auto It = Live.find(R);
  if (It != Live.end())
    for (const LiveSeg &L : It->second)
      for (unsigned I = L.A; I < L.E; ++I)
        P[I] += L.Sz;
  return P;
}

void AMDGPU::VectorBankPressure::clear() {
  Slots.clear();
  Live.clear();
  for (auto &P : Press)
    P.clear();
}

std::optional<MCRegister> AMDGPU::getPin(const MachineRegisterInfo &MRI,
                                         Register R) {
  if (!R.isVirtual() || !MRI.hasPinHint(R))
    return std::nullopt;
  Register H = MRI.getSimpleHint(R);
  return H.isPhysical() ? H.asMCReg() : MCRegister();
}

bool AMDGPU::isVGPRFormMFMA(const MachineInstr &MI) {
  return SIInstrInfo::isMAI(MI) && MI.getNumExplicitDefs() == 1 &&
         AMDGPU::getAGPRFormOp(MI.getOpcode()) != -1;
}

void AMDGPU::pinToAGPRFile(MachineRegisterInfo &MRI, const SIRegisterInfo &TRI,
                           Register R) {
  MRI.setRegClass(R, TRI.getEquivalentAGPRClass(MRI.getRegClass(R)));
  if (!MRI.hasPinHint(R))
    MRI.setPinHint(R, MCRegister());
}

void AMDGPU::applyAGPRPins(MachineFunction &MF, LiveIntervals &LIS,
                           ArrayRef<Register> Regs) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo *TII = ST.getInstrInfo();
  const SIRegisterInfo *TRI = ST.getRegisterInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  DenseSet<Register> Pinned(llvm::from_range, Regs);

  // Whether operand MO can hold its (pinned) register as the instruction
  // stands once the MFMAs of pinned results are in the AGPR form.
  auto TakesAGPR = [&](const MachineInstr &MI, const MachineOperand &MO) {
    unsigned OpNo = MO.getOperandNo();
    if (AMDGPU::isVGPRFormMFMA(MI) &&
        (OpNo == 0 || &MO == TII->getNamedOperand(MI, AMDGPU::OpName::src2)))
      return Pinned.contains(MI.getOperand(0).getReg()); // C/D: the form
    if (MI.isCopy()) {
      const MachineOperand &Other = MI.getOperand(OpNo == 0 ? 1 : 0);
      return Other.isReg() && Pinned.contains(Other.getReg());
    }
    if (MI.getOpcode() == AMDGPU::AV_MOV_B32_IMM_PSEUDO ||
        MI.getOpcode() == AMDGPU::AV_MOV_B64_IMM_PSEUDO ||
        MI.isImplicitDef() || MI.isKill())
      return true;
    if (MI.isInlineAsm() || OpNo >= MI.getDesc().getNumOperands())
      return false;
    const TargetRegisterClass *RC = TII->getRegClass(MI.getDesc(), OpNo);
    return RC && SIRegisterInfo::hasAGPRs(RC);
  };

  // Operands that need a VGPR copy, and the MFMAs that change form.
  SmallVector<MachineOperand *, 64> Fix;
  SmallVector<MachineInstr *, 64> Flip;
  SmallPtrSet<MachineInstr *, 32> Flipped;
  for (Register R : Regs)
    for (MachineOperand &MO : MRI.reg_nodbg_operands(R)) {
      MachineInstr &MI = *MO.getParent();
      if (AMDGPU::isVGPRFormMFMA(MI) && Pinned.contains(MI.getOperand(0).getReg()) &&
          Flipped.insert(&MI).second)
        Flip.push_back(&MI);
      if (!TakesAGPR(MI, MO))
        Fix.push_back(&MO);
    }
  for (MachineInstr *MI : Flip)
    MI->setDesc(TII->get(AMDGPU::getAGPRFormOp(MI->getOpcode())));

  SmallVector<Register, 64> Touched(Regs.begin(), Regs.end());
  for (MachineOperand *MO : Fix) {
    MachineInstr &MI = *MO->getParent();
    MachineBasicBlock &MBB = *MI.getParent();
    Register R = MO->getReg();
    unsigned Sub = MO->getSubReg();
    const TargetRegisterClass *VRC = TRI->getVGPRClassForBitWidth(
        Sub ? TRI->getSubRegIdxSize(Sub)
            : TRI->getRegSizeInBits(*MRI.getRegClass(R)));
    Register NV = MRI.createVirtualRegister(VRC);
    MachineInstr *Copy;
    if (MO->isDef()) {
      bool Undef = MO->isUndef();
      Copy = BuildMI(MBB, std::next(MI.getIterator()), MI.getDebugLoc(),
                     TII->get(TargetOpcode::COPY))
                 .addReg(R, Undef ? RegState::Define | RegState::Undef
                                  : RegState::Define,
                         Sub)
                 .addReg(NV);
      MO->setReg(NV);
      MO->setSubReg(0);
      MO->setIsUndef(false);
    } else {
      Copy = BuildMI(MBB, MI.getIterator(), MI.getDebugLoc(),
                     TII->get(TargetOpcode::COPY), NV)
                 .addReg(R, {}, Sub);
      MO->setReg(NV);
      MO->setSubReg(0);
      MO->setIsKill(false);
    }
    LIS.InsertMachineInstrInMaps(*Copy);
    Touched.push_back(NV);
  }
  for (Register R : Touched) {
    if (LIS.hasInterval(R))
      LIS.removeInterval(R);
    LIS.createAndComputeVirtRegInterval(R);
  }
}

namespace {

struct Web {
  SmallVector<Register, 4> Regs;
  bool Movable = true;
  bool HasMFMA = false;
  bool Acc = false; // holds an MFMA result (C/D), not only A/B operands
  double Cost = 0;    // copies x block frequency if moved
  bool LoopCopy = false; // some copy would sit in a loop
  unsigned Copies = 0; // static copy dwords if moved
  bool Moved = false;
  bool PinnedAGPR = false; // some value is pinned to an AGPR
  std::vector<int> Live; // dwords live per point
};

} // namespace


bool AMDGPU::isAGPRPartitionPreSchedEnabled() { return EnableAGPRPartition && PartitionPreSched; }

bool AMDGPU::partitionAGPRs(
    MachineFunction &MF, LiveIntervals &LIS,
    function_ref<double(const MachineBasicBlock &)> Freq, StringRef Where) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  if (!ST.hasGFX90AInsts() || !ST.hasMAIInsts())
    return false;
  const SIInstrInfo *TII = ST.getInstrInfo();
  const SIRegisterInfo *TRI = ST.getRegisterInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();

  auto IsVGPRVReg = [&](Register R) {
    if (!R.isVirtual())
      return false;
    const TargetRegisterClass *RC = MRI.getRegClass(R);
    return SIRegisterInfo::isVGPRClass(RC) || TRI->isVectorSuperClass(RC);
  };

  // 0. The user's fixed registers. Values held in named registers
  //    (llvm.read/write_register of a vector register) are COPYs to and from
  //    physical registers. They are not webs, but they hold registers: their
  //    live ranges count in the pressure below, or moving webs next to them
  //    overfills the AGPR file and spills. Any AGPR counts; an arch VGPR
  //    counts in a kernel unless it is a live-in (workitem ids), as kernels
  //    have no VGPR ABI.
  SmallSet<MCRegister, 32> FixedRegs;
  bool IsEntry = MF.getInfo<SIMachineFunctionInfo>()->isEntryFunction();
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB) {
      if (!MI.isCopy())
        continue;
      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isReg() || !MO.getReg().isPhysical())
          continue;
        MCRegister P = MO.getReg().asMCReg();
        if (TRI->isAGPR(MRI, P) ||
            (TRI->isVGPR(MRI, P) && IsEntry && !MRI.isLiveIn(P)))
          for (MCRegister Sub : TRI->subregs_inclusive(P))
            if (TRI->getRegSizeInBits(*TRI->getPhysRegBaseClass(Sub)) == 32)
              FixedRegs.insert(Sub);
      }
    }

  // 1. Webs.
  // A value copied whole into more than one register (a zero copied into
  // every accumulator tile) is shared, not part of a chain: joining through
  // it would glue independent tiles into one web that moves all or nothing.
  // Such copies start a web of their own; the copy from the shared value is
  // a cost, paid once.
  DenseMap<Register, unsigned> FullCopyUses;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB)
      if (MI.isCopy() && !MI.getOperand(0).getSubReg() &&
          !MI.getOperand(1).getSubReg() && MI.getOperand(1).getReg().isVirtual())
        ++FullCopyUses[MI.getOperand(1).getReg()];
  EquivalenceClasses<unsigned> EC;
  DenseSet<unsigned> Seeds, AccSeeds;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB) {
      if (AMDGPU::isVGPRFormMFMA(MI)) {
        Register D = MI.getOperand(0).getReg();
        if (!IsVGPRVReg(D))
          continue;
        Seeds.insert(D);
        AccSeeds.insert(D);
        EC.insert(D);
        const MachineOperand *C = TII->getNamedOperand(MI, AMDGPU::OpName::src2);
        if (C && C->isReg() && IsVGPRVReg(C->getReg()))
          EC.unionSets(D, C->getReg());
      }
      if (PartitionOperands && SIInstrInfo::isMFMA(MI)) {
        // A/B: AV operands in either form. A value loaded only for MFMAs
        // moves with no copy at all, so it is the cheapest relief.
        for (auto Name : {AMDGPU::OpName::src0, AMDGPU::OpName::src1}) {
          const MachineOperand *Op = TII->getNamedOperand(MI, Name);
          if (Op && Op->isReg() && IsVGPRVReg(Op->getReg()) &&
              !Op->getSubReg()) {
            Seeds.insert(Op->getReg());
            EC.insert(Op->getReg());
          }
        }
      }
      if (MI.isCopy()) {
        Register D = MI.getOperand(0).getReg(), S = MI.getOperand(1).getReg();
        if (IsVGPRVReg(D) && IsVGPRVReg(S) &&
            TRI->getRegSizeInBits(*MRI.getRegClass(D)) ==
                TRI->getRegSizeInBits(*MRI.getRegClass(S)) &&
            !MI.getOperand(0).getSubReg() && !MI.getOperand(1).getSubReg() &&
            FullCopyUses.lookup(S) <= 1)
          EC.unionSets(D, S);
      }
    }
  // Copy chains reach a seed only through EC; keep the classes with a seed.
  DenseMap<unsigned, unsigned> WebOf; // leader -> web index
  std::vector<Web> Webs;
  for (auto I = EC.begin(), E = EC.end(); I != E; ++I) {
    if (!(*I)->isLeader())
      continue;
    Web W;
    for (unsigned M : EC.members(**I)) {
      W.Regs.push_back(Register(M));
      W.HasMFMA |= Seeds.count(M);
      W.Acc |= AccSeeds.count(M);
    }
    if (!W.HasMFMA)
      continue;
    WebOf[(*I)->getData()] = Webs.size();
    Webs.push_back(std::move(W));
  }
  if (Webs.empty())
    return false;
  auto WebIdx = [&](Register R) -> int {
    if (!R.isVirtual() || !EC.contains(R))
      return -1;
    auto It = WebOf.find(EC.getLeaderValue(R));
    return It == WebOf.end() ? -1 : int(It->second);
  };

  // 2. Eligibility and cost.
  auto OpDwords = [&](const MachineOperand &MO) {
    const TargetRegisterClass *RC = MRI.getRegClass(MO.getReg());
    unsigned Bits = MO.getSubReg() ? TRI->getSubRegIdxSize(MO.getSubReg())
                                   : TRI->getRegSizeInBits(*RC);
    return divideCeil(Bits, 32);
  };
  // Whether operand MO of MI can hold an AGPR as it stands.
  auto TakesAGPR = [&](const MachineInstr &MI, const MachineOperand &MO,
                       int W) -> bool {
    unsigned OpNo = MO.getOperandNo();
    if (AMDGPU::isVGPRFormMFMA(MI)) {
      // C/D flip with the web of D; A/B are AV operands.
      int DW = WebIdx(MI.getOperand(0).getReg());
      if (OpNo == 0 || &MO == TII->getNamedOperand(MI, AMDGPU::OpName::src2))
        return DW == W;
    }
    if (MI.isCopy()) {
      const MachineOperand &Other = MI.getOperand(OpNo == 0 ? 1 : 0);
      return Other.isReg() && WebIdx(Other.getReg()) == W;
    }
    if (MI.getOpcode() == AMDGPU::AV_MOV_B32_IMM_PSEUDO ||
        MI.getOpcode() == AMDGPU::AV_MOV_B64_IMM_PSEUDO ||
        MI.isImplicitDef() || MI.isKill())
      return true;
    if (MI.isInlineAsm() || OpNo >= MI.getDesc().getNumOperands())
      return false;
    const TargetRegisterClass *RC = TII->getRegClass(MI.getDesc(), OpNo);
    return RC && SIRegisterInfo::hasAGPRs(RC);
  };

  for (unsigned WI = 0; WI < Webs.size(); ++WI) {
    Web &W = Webs[WI];
    for (Register R : W.Regs) {
      if (std::optional<MCRegister> Pin = AMDGPU::getPin(MRI, R)) {
        if (*Pin && SIRegisterInfo::isAGPRClass(TRI->getPhysRegBaseClass(*Pin)))
          W.PinnedAGPR = true;
        else
          W.Movable = false; // pinned to a VGPR, or to its VGPR class
      }
      for (MachineOperand &MO : MRI.reg_nodbg_operands(R)) {
        MachineInstr &MI = *MO.getParent();
        if (MI.isInlineAsm() || MO.isImplicit() ||
            (MO.isTied() && !AMDGPU::isVGPRFormMFMA(MI))) {
          W.Movable = false;
          continue;
        }
        if (TakesAGPR(MI, MO, WI))
          continue;
        unsigned DW = OpDwords(MO);
        W.Copies += DW;
        W.Cost += DW * Freq(*MI.getParent());
        W.LoopCopy |= Freq(*MI.getParent()) > 1.0;
      }
    }
  }

  // 3. Pressure per instruction: bank 0 the arch VGPRs (AV classes too),
  //    bank 1 the AGPRs.
  AMDGPU::VectorBankPressure BP;
  // At the def slot: the accumulator an MFMA kills is not counted next to
  // its result, which the register coalescer puts in the same registers.
  BP.collect(MF, LIS, 2, [&](Register R) {
               return TRI->hasVectorRegisters(MRI.getRegClass(R));
             });
  for (auto &[R, Segs] : BP.Live)
    BP.place(R, SIRegisterInfo::isAGPRClass(MRI.getRegClass(R)) ? 1 : 0, +1);
  const size_t N = BP.numPoints();
  std::vector<int> VG(BP.Press[0].begin(), BP.Press[0].begin() + N);
  std::vector<int> AG(BP.Press[1].begin(), BP.Press[1].begin() + N);
  for (MCRegister P : FixedRegs) {
    const LiveRange &LR = LIS.getRegUnit(*TRI->regunits(P).begin());
    std::vector<int> &Bank = TRI->isAGPR(MRI, P) ? AG : VG;
    for (size_t I = 0; I < N; ++I)
      if (LR.liveAt(BP.Slots[I]))
        ++Bank[I];
  }
  for (Web &W : Webs) {
    W.Live.assign(N, 0);
    for (Register R : W.Regs) {
      std::vector<unsigned> P = BP.profile(R);
      for (size_t I = 0; I < N; ++I)
        W.Live[I] += P[I];
    }
  }

  // 4. Choice.
  auto [MaxV, MaxA] = ST.getMaxNumVectorRegs(MF.getFunction());
  const int Limit = int(MaxV) - int(PartitionMargin);
  auto Fits = [&](const Web &W) {
    for (size_t I = 0; I < N; ++I)
      if (AG[I] + W.Live[I] > int(MaxA))
        return false;
    return true;
  };
  auto Move = [&](Web &W) {
    W.Moved = true;
    for (size_t I = 0; I < N; ++I) {
      VG[I] -= W.Live[I];
      AG[I] += W.Live[I];
    }
  };
  int PeakV0 = *std::max_element(VG.begin(), VG.end());
  unsigned NumPinned = 0;
  for (Web &W : Webs)
    if (W.PinnedAGPR && W.Movable && Fits(W)) {
      Move(W);
      ++NumPinned;
    }
  while (true) {
    int Best = -1;
    double BestScore = 0;
    for (unsigned WI = 0; WI < Webs.size(); ++WI) {
      Web &W = Webs[WI];
      if (W.Moved || !W.Movable)
        continue;
      long Gain = 0;
      for (size_t I = 0; I < N; ++I)
        if (VG[I] > Limit)
          Gain += std::min(W.Live[I], VG[I] - Limit);
      if (Gain == 0)
        continue;
      double Score = double(Gain) / (1.0 + W.Cost);
      if (Score > BestScore && Fits(W)) {
        Best = WI;
        BestScore = Score;
      }
    }
    if (Best < 0)
      break;
    Move(Webs[Best]);
  }
  for (Web &W : Webs)
    if (!W.Moved && W.Movable && W.Acc &&
        (PartitionAll || (PartitionFree && !W.LoopCopy)) &&
        Fits(W))
      Move(W);

  unsigned NumMoved = 0, CopyDW = 0;
  for (Web &W : Webs)
    if (W.Moved) {
      ++NumMoved;
      CopyDW += W.Copies;
    }
  if (PartitionReport) {
    errs() << "agpr-partition " << Where << " " << MF.getName() << ": " << Webs.size()
           << " webs, moved " << NumMoved << " (" << NumPinned
           << " pinned; copy dwords " << CopyDW
           << "); arch VGPR peak " << PeakV0 << " -> "
           << *std::max_element(VG.begin(), VG.end()) << " (budget " << MaxV
           << " margin " << PartitionMargin << "), AGPR peak "
           << *std::max_element(AG.begin(), AG.end()) << "/" << MaxA << "; "
           << FixedRegs.size() << " fixed user registers\n";
    for (unsigned WI = 0; WI < Webs.size(); ++WI) {
      const Web &W = Webs[WI];
      errs() << "  web " << WI << ": " << W.Regs.size() << " regs, peak "
             << *std::max_element(W.Live.begin(), W.Live.end()) << " dw, "
             << (W.Movable ? "" : "not movable, ")
             << (W.PinnedAGPR ? "pinned to AGPR, " : "") << "copies " << W.Copies
             << " dw cost " << W.Cost << (W.Moved ? "  -> AGPR" : "");
      if (!W.Moved && W.Movable) {
        long G = 0;
        for (size_t I = 0; I < N; ++I)
          if (VG[I] > Limit)
            G += std::min(W.Live[I], VG[I] - Limit);
        errs() << "  [gain " << G << (Fits(W) ? "" : ", no AGPR room") << "]";
      }
      errs() << "\n";
    }
  }
  if (!NumMoved)
    return false;

  // 4b. Tail split. A web moved to AGPRs for a loop usually need not stay
  //     there after it: pressure is low and VALU reads it (rescale,
  //     normalize, convert), each read or write back a copy. For a
  //     top-level loop with one exit block, entered from outside only at
  //     that block, and from which the loop cannot be reached again, the
  //     registers of a moved accumulator web get a new register in the code
  //     after the loop, from one COPY out of the AGPRs at the exit. Done
  //     when those VALU copies cost more than the exit COPY, and the tail
  //     fits the arch VGPRs after the loop. The decision above is unchanged;
  //     only the tail leaves the AGPRs.
  SmallPtrSet<const MachineInstr *, 16> ExitCopies;
  DenseSet<Register> TailRegs; // web registers wholly after a loop: not pinned
  unsigned NumTails = 0;
  if (PartitionExitSplit && NumMoved) {
    MachineDominatorTree MDT(MF);
    MachineLoopInfo MLI(MDT);
    for (MachineLoop *L : MLI) {
      MachineBasicBlock *Exit = L->getUniqueExitBlock();
      if (!Exit)
        continue;
      SmallPtrSet<MachineBasicBlock *, 32> After;
      SmallVector<MachineBasicBlock *, 16> Work{Exit};
      bool Bad = false;
      while (!Work.empty() && !Bad) {
        MachineBasicBlock *B = Work.pop_back_val();
        if (L->contains(B))
          Bad = true;
        else if (After.insert(B).second)
          append_range(Work, B->successors());
      }
      for (MachineBasicBlock *B : After)
        if (B != Exit && any_of(B->predecessors(), [&](MachineBasicBlock *P) {
              return !After.count(P);
            }))
          Bad = true;
      if (Bad)
        continue;
      std::vector<char> InAfter(N);
      for (size_t I = 0; I < N; ++I)
        InAfter[I] = After.count(LIS.getMBBFromIndex(BP.Slots[I])) != 0;
      auto IsAfter = [&](const MachineOperand &MO) {
        return After.count(MO.getParent()->getParent()) != 0;
      };
      for (unsigned WI = 0; WI < Webs.size(); ++WI) {
        Web &W = Webs[WI];
        if (!W.Moved || !W.Acc || W.PinnedAGPR)
          continue;
        double TailCost = 0, ExitCost = 0;
        for (Register R : W.Regs) {
          for (MachineOperand &MO : MRI.reg_nodbg_operands(R))
            if (IsAfter(MO) && !TakesAGPR(*MO.getParent(), MO, WI))
              TailCost += OpDwords(MO) * Freq(*MO.getParent()->getParent());
          if (LIS.hasInterval(R) && LIS.isLiveInToMBB(LIS.getInterval(R), Exit))
            ExitCost += divideCeil(TRI->getRegSizeInBits(*MRI.getRegClass(R)), 32) *
                        Freq(*Exit);
        }
        if (TailCost <= ExitCost)
          continue;
        bool Fit = true;
        for (size_t I = 0; I < N && Fit; ++I)
          if (InAfter[I] && VG[I] + W.Live[I] > Limit)
            Fit = false;
        if (!Fit)
          continue;
        for (size_t I = 0; I < N; ++I)
          if (InAfter[I]) {
            VG[I] += W.Live[I];
            AG[I] -= W.Live[I];
          }
        ++NumTails;
        for (Register R : W.Regs) {
          bool InLoopOrBefore = false, HasAfter = false;
          for (MachineOperand &MO : MRI.reg_operands(R))
            (IsAfter(MO) ? HasAfter : InLoopOrBefore) = true;
          if (!HasAfter)
            continue;
          if (!InLoopOrBefore) {
            TailRegs.insert(R);
            continue;
          }
          Register New = MRI.createVirtualRegister(MRI.getRegClass(R));
          bool LiveIn =
              LIS.hasInterval(R) && LIS.isLiveInToMBB(LIS.getInterval(R), Exit);
          for (MachineOperand &MO : make_early_inc_range(MRI.reg_operands(R)))
            if (IsAfter(MO))
              MO.setReg(New);
          if (LiveIn) {
            MachineInstr *Copy =
                BuildMI(*Exit, Exit->getFirstNonPHI(), DebugLoc(),
                        TII->get(TargetOpcode::COPY), New)
                    .addReg(R);
            LIS.InsertMachineInstrInMaps(*Copy);
            ExitCopies.insert(Copy);
          }
          LIS.removeInterval(R);
          LIS.createAndComputeVirtRegInterval(R);
          LIS.createAndComputeVirtRegInterval(New);
        }
      }
    }
  }
  if (PartitionReport && NumTails)
    errs() << "agpr-partition " << Where << " " << MF.getName() << ": "
           << NumTails << " moved webs keep their tail after a loop in VGPRs ("
           << ExitCopies.size() << " exit copies)\n";

  // 5. Pin and apply: the moved webs get the class-only pin "a", the same
  //    representation as !llvm.pin.register !{!"a"} after selection, and the
  //    instructions are made to agree with it (AGPR-form MFMAs, copies at
  //    operands that cannot hold an AGPR).
  SmallVector<Register, 64> Pinned;
  for (Web &W : Webs)
    if (W.Moved)
      for (Register R : W.Regs) {
        if (TailRegs.count(R))
          continue;
        AMDGPU::pinToAGPRFile(MRI, *TRI, R);
        Pinned.push_back(R);
      }
  AMDGPU::applyAGPRPins(MF, LIS, Pinned);
  return true;
}

namespace {

class AMDGPUAGPRPartitionLegacy : public MachineFunctionPass {
public:
  static char ID;
  AMDGPUAGPRPartitionLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "AMDGPU AGPR Partition"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addPreserved<LiveIntervalsWrapperPass>();
    AU.addRequired<MachineBlockFrequencyInfoWrapperPass>();
    AU.addPreserved<SlotIndexesWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!EnableAGPRPartition || skipFunction(MF.getFunction()))
      return false;
    LiveIntervals &LIS = getAnalysis<LiveIntervalsWrapperPass>().getLIS();
    auto &MBFI = getAnalysis<MachineBlockFrequencyInfoWrapperPass>().getMBFI();
    return AMDGPU::partitionAGPRs(
        MF, LIS,
        [&](const MachineBasicBlock &MBB) {
          return MBFI.getBlockFreqRelativeToEntryBlock(&MBB);
        },
        "pre-RA");
  }
};

} // namespace

char AMDGPUAGPRPartitionLegacy::ID = 0;
char &llvm::AMDGPUAGPRPartitionLegacyID = AMDGPUAGPRPartitionLegacy::ID;

INITIALIZE_PASS_BEGIN(AMDGPUAGPRPartitionLegacy, DEBUG_TYPE,
                      "AMDGPU AGPR Partition", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineBlockFrequencyInfoWrapperPass)
INITIALIZE_PASS_END(AMDGPUAGPRPartitionLegacy, DEBUG_TYPE,
                    "AMDGPU AGPR Partition", false, false)
