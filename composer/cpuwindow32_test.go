package composer_test

import (
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/quant"
)

func TestCPUActWindow(t *testing.T) {
	for _, c := range []struct {
		types      []quant.Type
		card, host int
	}{
		{[]quant.Type{quant.F32, quant.Q2_K}, 256, 32},
		{[]quant.Type{quant.IQ1_S, quant.Q4_K}, 256, 32},
		{[]quant.Type{quant.IQ3_XXS, quant.Q4_K}, 256, 32},
		{[]quant.Type{quant.Q4_K, quant.Q6_K}, 256, 256},
		{[]quant.Type{quant.Q4_0, quant.Q2_K}, 32, 32},
	} {
		if card, host := composer.ActWindow(c.types), composer.CPUActWindow(c.types); card != c.card || host != c.host {
			t.Errorf("%v: card %d and CPU %d, want %d and %d", c.types, card, host, c.card, c.host)
		}
	}
}
