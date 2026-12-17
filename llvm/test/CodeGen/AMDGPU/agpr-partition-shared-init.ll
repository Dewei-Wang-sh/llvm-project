; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs -amdgpu-agpr-partition -amdgpu-agpr-partition-operands=0 -amdgpu-agpr-partition-report -o /dev/null %s 2>&1 | FileCheck %s

; Two accumulator chains start from the same value. After PHI elimination each
; chain's start is a COPY of that shared value (kept alive after the loop,
; so the coalescer cannot merge it into either chain). Joining through it would make
; the two independent chains one web that moves all or nothing; instead each
; copy starts its own web.

; CHECK: agpr-partition {{.*}} two_chains: 2 webs

define amdgpu_kernel void @two_chains(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gep = getelementptr <4 x float>, ptr addrspace(1) %in, i32 %tid
  %init = load <4 x float>, ptr addrspace(1) %gep, align 16
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc0 = phi <4 x float> [ %init, %entry ], [ %m0, %loop ]
  %acc1 = phi <4 x float> [ %init, %entry ], [ %m1, %loop ]
  %f = sitofp i32 %i to float
  %m0 = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %f, float 1.0, <4 x float> %acc0, i32 0, i32 0, i32 0)
  %m1 = call <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float %f, float 2.0, <4 x float> %acc1, i32 0, i32 0, i32 0)
  %i.next = add i32 %i, 1
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  %o0 = getelementptr <4 x float>, ptr addrspace(1) %out, i32 %tid
  store <4 x float> %m0, ptr addrspace(1) %o0, align 16
  %o1 = getelementptr <4 x float>, ptr addrspace(1) %o0, i32 64
  store <4 x float> %m1, ptr addrspace(1) %o1, align 16
  %o2 = getelementptr <4 x float>, ptr addrspace(1) %o0, i32 128
  store <4 x float> %init, ptr addrspace(1) %o2, align 16
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare <4 x float> @llvm.amdgcn.mfma.f32.4x4x1f32(float, float, <4 x float>, i32, i32, i32)
