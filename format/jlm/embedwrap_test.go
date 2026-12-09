package jlm

import "testing"

// TestEmbedWrapRoundTrips holds an embedding model's instruction through the
// config's encoding, with and without a pool that skips rows before it, and
// a config without one leaves none.
func TestEmbedWrapRoundTrips(t *testing.T) {
	w := [2]string{"<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>"}
	for _, from := range []uint32{0, 5} {
		c := &Config{NLayer: 1, NEmbd: 8, NHead: 1, NKVHead: 1, HeadDim: 8, NRot: 8, NFFN: 16,
			NVocab: 32, NCtx: 64, PoolFrom: from, EmbedWrap: w}
		got, err := decodeConfig(encodeConfig(c))
		if err != nil {
			t.Fatal(err)
		}
		if got.EmbedWrap != w || got.PoolFrom != from {
			t.Fatalf("the instruction came back as %q pooling from %d, want %q from %d", got.EmbedWrap, got.PoolFrom, w, from)
		}
		c.EmbedWrap = [2]string{}
		if got, err = decodeConfig(encodeConfig(c)); err != nil || got.EmbedWrap != [2]string{} {
			t.Fatalf("a config with no instruction decoded %q (%v)", got.EmbedWrap, err)
		}
	}
}
