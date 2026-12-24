package server

import (
	"context"
	"testing"

	"connectrpc.com/connect"

	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestHostPageCacheIsOneAndResizable: every model the engine loads pages
// through the engine's one host page cache; SetHostPageCache resizes it and
// answers with what it applied, GetStats reports it, and a size the call
// cannot mean is refused naming the field.
//
// VIOLATION SIGNATURE. A model given a cache of its own: its pages are not
// the engine's cache's, and the stats' cache holds nothing after the model
// paged.
func TestHostPageCacheIsOneAndResizable(t *testing.T) {
	e, lm, c := loadedEngine(t, smallModel, "small", LoadOptions{})
	ctx := context.Background()
	if got := lm.inst.PageCache(); got != e.HostPageCache() {
		t.Fatal("the loaded model's instance pages through a cache that is not the engine's")
	}
	page, dense := lm.m.PageSize(), lm.m.DenseBytes()
	if _, err := c.placement.SetPageBudget(ctx, req(&v1.SetPageBudgetRequest{ModelId: "small", BudgetBytes: dense + page})); err != nil {
		t.Fatal(err)
	}
	if _, err := c.inference.Complete(ctx, req(&v1.GenerateRequest{ModelId: "small", Prompt: text("Once upon a time"), MaxTokens: 8})); err != nil {
		t.Fatal(err)
	}
	st, err := c.telemetry.GetStats(ctx, req(&v1.GetStatsRequest{}))
	if err != nil {
		t.Fatal(err)
	}
	hc := st.Msg.GetHostPageCache()
	if hc.GetSize().GetAuto() != true || len(hc.GetPools()) != 1 || hc.GetPools()[0].GetLocation() != "host" {
		t.Fatalf("the stats' cache is %v: want auto, one host pool", hc)
	}
	if hc.GetPools()[0].GetHeldBytes() == 0 || hc.GetAdmitted() == 0 {
		t.Fatalf("a model paging under a one-page budget left the engine's cache nothing: %v", hc)
	}

	off, err := c.placement.SetHostPageCache(ctx, req(&v1.SetHostPageCacheRequest{Size: &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Off{Off: true}}}))
	if err != nil {
		t.Fatal(err)
	}
	if !off.Msg.GetCache().GetSize().GetOff() || off.Msg.GetCache().GetPools()[0].GetHeldBytes() != 0 {
		t.Fatalf("SetHostPageCache(off) answered %v: want off, nothing held", off.Msg.GetCache())
	}
	sized, err := c.placement.SetHostPageCache(ctx, req(&v1.SetHostPageCacheRequest{Size: &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Bytes{Bytes: 3 * page}}}))
	if err != nil {
		t.Fatal(err)
	}
	if sized.Msg.GetCache().GetSize().GetBytes() != 3*page || sized.Msg.GetCache().GetPools()[0].GetEffectiveBytes() > 3*page {
		t.Fatalf("SetHostPageCache(%d bytes) answered %v", 3*page, sized.Msg.GetCache())
	}
	for _, bad := range []*v1.SetHostPageCacheRequest{
		{},
		{Size: &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Percent{Percent: 0}}},
		{Size: &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Percent{Percent: 150}}},
	} {
		if _, err := c.placement.SetHostPageCache(ctx, req(bad)); connect.CodeOf(err) != connect.CodeInvalidArgument {
			t.Fatalf("SetHostPageCache(%v): %v, want invalid argument", bad, err)
		}
	}
}
