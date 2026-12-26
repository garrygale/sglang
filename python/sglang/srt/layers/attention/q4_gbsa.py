"""Forward only, preselected tokens. Causality is encoded in slots."""
import torch
import os
_seen=set()

def attend(q,k,v,slots,scale,stage):
    from sgl_kernel_npu.operators.attention import generic_block_sparse_attention as op, generic_block_sparse_attention_metadata as meta
    t,h,d=q.shape
    n,g,_=k.shape
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16 and d==256 and h%g==0
    assert k.shape==v.shape and slots.shape[0]==t and slots.ndim==2
    valid=(slots>=0)&(slots<n)
    count=valid.sum(-1,dtype=torch.int32)
    ids=torch.where(valid,slots,n).int().sort(-1).values
    ids=torch.where(ids==n,0,ids)
    idx=ids.unsqueeze(0).expand(g,-1,-1).contiguous()
    cnt=count.clamp_min(1).expand(g,-1).contiguous()
    def cu(length):
        return torch.arange(2,device=q.device,dtype=torch.int64)*length
    kw=dict(cu_seqlens_q=cu(t),cu_seqlens_kv=cu(n),layout_kv="TND",mask_mode=0,softmax_precision=0)
    m=meta(idx,cnt,h,g,d,[1,1],max_seqlen_q=t,max_seqlen_kv=n,**kw)
    out,_=op(q.contiguous(),k.contiguous(),v.contiguous(),idx,cnt,[1,1],metadata=m,softmax_scale=scale,**kw)
    if stage not in _seen:
        print('GBSA_CALL',stage,q.shape,k.shape,idx.shape,flush=True)
        _seen.add(stage)
    return out.masked_fill((count==0)[:,None,None],0)

def compare(out,ref,stage):
    err=(out.float()-ref.float()).abs()
    print("GBSA_COMPARE",stage,err.max().item(),err.mean().item(),flush=True)
    torch.testing.assert_close(out,ref,atol=.03125,rtol=.02)

def capture(q,k,v,slots,scale,original):
    def run(x):
        return attend(x,k,v,slots,scale or 0.0625,'capture')
    out=torch.cat([run(x) for x in q.unbind(0)]) if q.ndim==4 else run(q)
    if os.getenv('GBSA_CAPTURE')=='check' and ('capture_checked' not in _seen or os.getenv('GBSA_CHECK_ALL')):
        compare(out,original(),'capture')
        _seen.add('capture_checked')
    return out
