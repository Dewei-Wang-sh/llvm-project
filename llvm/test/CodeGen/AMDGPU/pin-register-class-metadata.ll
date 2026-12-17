; A class-only !llvm.pin.register ("a", "v") picks the register file of an
; MFMA accumulator, not a register: "a" selects the AGPR form, "v" the VGPR
; form even when the default is the AGPR form. The pin is kept on the result
; (pin-hint in MIR), and the post-schedule AGPR choice leaves a VGPR-pinned
; accumulator where it is.
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs < %s | FileCheck --check-prefixes=CHECK,DEF %s
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs -amdgpu-mfma-vgpr-form=0 < %s | FileCheck --check-prefixes=CHECK,AFORM %s
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs -amdgpu-agpr-partition -amdgpu-agpr-partition-all < %s | FileCheck --check-prefixes=CHECK,ACC %s
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -stop-after=finalize-isel < %s | FileCheck --check-prefix=MIR %s

; CHECK-LABEL: loop_a:
; CHECK-NOT: v_accvgpr_read
; CHECK: v_mfma_f32_4x4x1_16b_f32 a[{{[0-9]+:[0-9]+}}], v{{[0-9]+}}, v{{[0-9]+}}, a[{{[0-9]+:[0-9]+}}]
; CHECK-NOT: v_accvgpr_write
; CHECK: s_cbranch_scc1

; CHECK-LABEL: loop_v:
; CHECK: v_mfma_f32_4x4x1_16b_f32 v[{{[0-9]+:[0-9]+}}], v{{[0-9]+}}, v{{[0-9]+}}, v[{{[0-9]+:[0-9]+}}]

; CHECK-LABEL: loop_none:
; DEF: v_mfma_f32_4x4x1_16b_f32 v[{{[0-9]+:[0-9]+}}], v{{[0-9]+}}, v{{[0-9]+}}, v[{{[0-9]+:[0-9]+}}]
; AFORM: v_mfma_f32_4x4x1_16b_f32 a[{{[0-9]+:[0-9]+}}], v{{[0-9]+}}, v{{[0-9]+}}, a[{{[0-9]+:[0-9]+}}]
; ACC: v_mfma_f32_4x4x1_16b_f32 a[{{[0-9]+:[0-9]+}}], v{{[0-9]+}}, v{{[0-9]+}}, a[{{[0-9]+:[0-9]+}}]

; MIR-LABEL: name: loop_a
; MIR: - { id: [[A:[0-9]+]], class: areg_128_align2, preferred-register: '', flags: [  ],
; MIR-NEXT: pin-hint: true }
; MIR: %[[A]]:areg_128_align2 = V_MFMA_F32_4X4X1F32_e64
; MIR-LABEL: name: loop_v
; MIR: - { id: [[V:[0-9]+]], class: vreg_128_align2, preferred-register: '', flags: [  ],
; MIR-NEXT: pin-hint: true }
; MIR: %[[V]]:vreg_128_align2 = V_MFMA_F32_4X4X1F32_vgprcd_e64
; MIR-LABEL: name: loop_none
; MIR-NOT: pin-hint

define amdgpu_kernel void @loop_a(ptr addrspace(1) %p, i32 %n) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %g = getelementptr <4 x float>, ptr addrspace(1) %p, i32 %id
  br label %body
body:
  %i = phi i32 [ 0, %entry ], [ %i1, %body ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %m, %body ]
  %x = load <4 x float>, ptr addrspace(1) %g
  %a = extractelement <4 x float> %x, i32 0
  %b = extractelement <4 x float> %x, i32 1
  %m = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %a, float %b, <4 x float> %acc, i32 0, i32 0, i32 0), !llvm.pin.register !0
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %body, label %exit
exit:
  store <4 x float> %m, ptr addrspace(1) %g
  ret void
}

define amdgpu_kernel void @loop_v(ptr addrspace(1) %p, i32 %n) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %g = getelementptr <4 x float>, ptr addrspace(1) %p, i32 %id
  br label %body
body:
  %i = phi i32 [ 0, %entry ], [ %i1, %body ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %m, %body ]
  %x = load <4 x float>, ptr addrspace(1) %g
  %a = extractelement <4 x float> %x, i32 0
  %b = extractelement <4 x float> %x, i32 1
  %m = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %a, float %b, <4 x float> %acc, i32 0, i32 0, i32 0), !llvm.pin.register !1
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %body, label %exit
exit:
  store <4 x float> %m, ptr addrspace(1) %g
  ret void
}

; No pin: the default form.
define amdgpu_kernel void @loop_none(ptr addrspace(1) %p, i32 %n) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %g = getelementptr <4 x float>, ptr addrspace(1) %p, i32 %id
  br label %body
body:
  %i = phi i32 [ 0, %entry ], [ %i1, %body ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %m, %body ]
  %x = load <4 x float>, ptr addrspace(1) %g
  %a = extractelement <4 x float> %x, i32 0
  %b = extractelement <4 x float> %x, i32 1
  %m = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %a, float %b, <4 x float> %acc, i32 0, i32 0, i32 0)
  %i1 = add i32 %i, 1
  %c = icmp slt i32 %i1, %n
  br i1 %c, label %body, label %exit
exit:
  store <4 x float> %m, ptr addrspace(1) %g
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()
declare <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float, float, <4 x float>, i32, i32, i32)
!0 = !{!"a"}
!1 = !{!"v"}
