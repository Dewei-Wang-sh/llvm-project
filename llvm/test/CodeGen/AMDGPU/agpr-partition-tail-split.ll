; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs -amdgpu-agpr-partition -amdgpu-agpr-partition-all -amdgpu-agpr-partition-operands=0 -amdgpu-agpr-partition-report -o - %s 2>&1 | FileCheck %s
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs -amdgpu-agpr-partition -amdgpu-agpr-partition-all -amdgpu-agpr-partition-operands=0 -amdgpu-agpr-partition-exit-split=0 -o - %s 2>&1 | FileCheck %s --check-prefix=NOSPLIT

; The accumulator moves to AGPRs for the loop. After the loop VALU reads it
; more than once per element. Without the tail split each VALU use reads the
; AGPR again; with it the accumulator is copied out once at the loop exit and
; the code after the loop uses arch VGPRs.

; CHECK: tail_rescale: 1 moved webs keep their tail after a loop in VGPRs (1 exit copies)
; CHECK-LABEL: {{^}}tail_rescale:
; CHECK-COUNT-4: v_accvgpr_read_b32
; CHECK-NOT: v_accvgpr_read_b32
; CHECK: s_endpgm
; NOSPLIT-LABEL: {{^}}tail_rescale:
; NOSPLIT-COUNT-8: v_accvgpr_read_b32
; NOSPLIT: s_endpgm

define amdgpu_kernel void @tail_rescale(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n, float %s0, float %s1, float %s2) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %m, %loop ]
  %f = sitofp i32 %i to float
  %m = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %f, float 1.0, <4 x float> %acc, i32 0, i32 0, i32 0)
  %i.next = add i32 %i, 1
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %v0 = insertelement <4 x float> poison, float %s0, i32 0
  %sv0 = shufflevector <4 x float> %v0, <4 x float> poison, <4 x i32> zeroinitializer
  %v1 = insertelement <4 x float> poison, float %s1, i32 0
  %sv1 = shufflevector <4 x float> %v1, <4 x float> poison, <4 x i32> zeroinitializer
  %v2 = insertelement <4 x float> poison, float %s2, i32 0
  %sv2 = shufflevector <4 x float> %v2, <4 x float> poison, <4 x i32> zeroinitializer
  %r0 = fmul <4 x float> %m, %sv0
  %r1 = fadd <4 x float> %r0, %sv1
  %r2 = fmul <4 x float> %r1, %sv2
  %r3 = fadd <4 x float> %r2, %m
  %o = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %tid
  store <4 x float> %r3, ptr addrspace(1) %o, align 16
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float, float, <4 x float>, i32, i32, i32)
