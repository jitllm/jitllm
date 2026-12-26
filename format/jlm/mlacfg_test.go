package jlm

import "testing"

// TestLatentBlockValueWidthMayEqualTheKeyWidth holds the container's zero
// value width to its contract: zero is "the same as HeadDim", so a latent
// block whose value head is as wide as its key head decodes, and one with no
// rotary width does not.
func TestLatentBlockValueWidthMayEqualTheKeyWidth(t *testing.T) {
	base := func() *Config {
		return &Config{NLayer: 3, NEmbd: 64, NHead: 4, NKVHead: 1,
			HeadDim: 32, NRot: 8, NFFN: 32, NVocab: 100, KVLoraRank: 16,
			RMSEps: 1e-5, RopeBase: 1e4, EmbdScale: 1}
	}
	if _, err := decodeConfig(encodeConfig(base())); err != nil {
		t.Errorf("a latent block with HeadDimV equal to HeadDim: %v", err)
	}
	b := base()
	b.NRot = 0
	if _, err := decodeConfig(encodeConfig(b)); err == nil {
		t.Error("a latent block with no rotary width decoded")
	}
}
