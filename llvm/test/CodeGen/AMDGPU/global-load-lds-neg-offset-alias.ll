; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 < %s | FileCheck %s

; Negative immediate offsets on global_load_lds end up in the memory operands;
; alias queries between them and other memory accesses must not assert.

; CHECK-LABEL: neg:
; CHECK: global_load_lds_dword v{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}] offset:-16
; CHECK: ds_read_b32
; CHECK: global_load_lds_dword v{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}] offset:-8
declare void @llvm.amdgcn.global.load.lds(ptr addrspace(1), ptr addrspace(3), i32, i32, i32)
define amdgpu_kernel void @neg(ptr addrspace(1) %g, ptr addrspace(3) %l, ptr addrspace(1) %out) {
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr i32, ptr addrspace(1) %g, i32 %tid
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %p, ptr addrspace(3) %l, i32 4, i32 -16, i32 0)
  %q = getelementptr i32, ptr addrspace(3) %l, i32 %tid
  %v = load i32, ptr addrspace(3) %q
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %p, ptr addrspace(3) %l, i32 4, i32 -8, i32 0)
  store i32 %v, ptr addrspace(1) %out
  ret void
}
declare i32 @llvm.amdgcn.workitem.id.x()
