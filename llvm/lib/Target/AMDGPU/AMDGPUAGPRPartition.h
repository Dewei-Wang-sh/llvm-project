//===- AMDGPUAGPRPartition.h - Split vector values into VGPRs/AGPRs -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Pieces of AMDGPUAGPRPartition used by more than one pass: register
/// pressure per bank in the final instruction order, and register pins.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUAGPRPARTITION_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUAGPRPARTITION_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include <optional>
#include <vector>

namespace llvm {

class LiveIntervals;
class MachineBasicBlock;
class MachineFunction;
class MachineInstr;
class MachineRegisterInfo;
class SIRegisterInfo;

namespace AMDGPU {

/// Liveness and bank pressure at every instruction of the final order.
struct VectorBankPressure {
  /// Per register: instruction-index ranges [A, E) where (part of) it is live,
  /// and how many registers are live there (from the subranges when there are
  /// any).
  struct LiveSeg {
    unsigned A, E, Sz;
  };
  /// The def slots of the non-debug instructions. A register counts at an
  /// instruction where it is live across its def slot: results and early
  /// clobbers count there, values the instruction kills do not.
  std::vector<SlotIndex> Slots;
  DenseMap<Register, SmallVector<LiveSeg, 4>> Live;
  /// Per bank: registers placed there that are live at each instruction.
  std::vector<std::vector<unsigned>> Press;

  /// Record the liveness of the virtual registers \p Take accepts, and clear
  /// \p NumBanks banks. Nothing is placed.
  void collect(const MachineFunction &MF, const LiveIntervals &LIS,
               unsigned NumBanks, function_ref<bool(Register)> Take);
  /// Whether \p R fits in bank \p B, whose capacity is \p Cap, everywhere it
  /// is live.
  bool fits(Register R, unsigned B, unsigned Cap) const;
  /// Add (\p Sign 1) or remove (-1) \p R in bank \p B.
  void place(Register R, unsigned B, int Sign);
  /// The registers of \p R live at each instruction (0 elsewhere).
  std::vector<unsigned> profile(Register R) const;
  unsigned numPoints() const { return Slots.size(); }
  void clear();
};

/// The user's pin on \p R (!llvm.pin.register, or pin-hint in MIR): the
/// requested register, or an invalid register for a class-only pin (the value
/// stays in the file of its class). std::nullopt without a pin.
std::optional<MCRegister> getPin(const MachineRegisterInfo &MRI, Register R);

/// Whether \p MI is an MFMA in the VGPR form (C/D in arch VGPRs) that has an
/// AGPR form.
bool isVGPRFormMFMA(const MachineInstr &MI);

/// Pin \p R to the AGPR file with a class-only pin, the representation
/// selection gives !llvm.pin.register !{!"a"}: the AGPR class of its size, and
/// MachineRegisterInfo::setPinHint without a register. A register the user
/// already requested for \p R is kept.
void pinToAGPRFile(MachineRegisterInfo &MRI, const SIRegisterInfo &TRI,
                   Register R);

/// Make the instructions agree with the AGPR pins of \p Regs (each pinned with
/// pinToAGPRFile): a VGPR-form MFMA whose result is in \p Regs switches to the
/// AGPR form, and an operand of a register in \p Regs that cannot hold an
/// AGPR reads or writes a new arch VGPR through a copy. A copy between two
/// registers of \p Regs needs nothing. Live intervals are recomputed for the
/// touched registers.
void applyAGPRPins(MachineFunction &MF, LiveIntervals &LIS,
                   ArrayRef<Register> Regs);

/// Whether -amdgpu-agpr-partition-presched asks the GCN scheduler to decide
/// before its stages.
bool isAGPRPartitionPreSchedEnabled();

/// Decide which values go to the AGPR file and apply it. \p Freq weighs the
/// copies a choice needs per block; \p Where names the caller in the report.
/// Returns whether anything moved.
bool partitionAGPRs(MachineFunction &MF, LiveIntervals &LIS,
                    function_ref<double(const MachineBasicBlock &)> Freq,
                    StringRef Where);

} // namespace AMDGPU
} // namespace llvm

#endif
