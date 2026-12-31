; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 < %s | FileCheck %s

; A global_load_lds with a negative immediate offset writes LDS before its IR
; pointer. Alias analysis is still asked (with a size on both sides of the
; pointer), so the read of a different LDS buffer gets no order edge to the
; DMA and the scheduler may issue it first.

; CHECK-LABEL: k:
; CHECK: ds_read_b32
; CHECK: global_load_lds_dword v{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}] offset:-16

@X = internal addrspace(3) global [256 x i32] poison, align 16
@Y = internal addrspace(3) global [256 x i32] poison, align 16

define amdgpu_kernel void @k(ptr addrspace(1) %g, ptr addrspace(1) %out) {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr i32, ptr addrspace(1) %g, i32 %tid
  %x = getelementptr i8, ptr addrspace(3) @X, i32 64
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %p, ptr addrspace(3) %x, i32 4, i32 -16, i32 0)
  %q = getelementptr i32, ptr addrspace(3) @Y, i32 %tid
  %v = load i32, ptr addrspace(3) %q
  %o = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %v, ptr addrspace(1) %o
  ret void
}

declare void @llvm.amdgcn.global.load.lds(ptr addrspace(1), ptr addrspace(3), i32, i32, i32)
declare i32 @llvm.amdgcn.workitem.id.x()
