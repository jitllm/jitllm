package composer

import (
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
)

// ActWindow is how many activation elements share one int8 scale for a model
// whose matrices are of types: decided once for the model, so every device
// quantizes a row alike and the devices agree on token ids. A k-quant's
// weights carry a scale per 256-element super-block, so a model of k-quants
// alone takes the super-block; a 32-wide weight block wants a 32-wide
// scale, and a model holding one keeps the narrow window. The window is the
// Step's ActWindow every composition of the model is asked at.
func ActWindow(types []quant.Type) int {
	const narrow, super = 32, 256
	any := false
	for _, t := range types {
		q, ok := layout.QuantOf(t)
		if !ok {
			continue
		}
		if layout.NarrowScales(q) {
			return narrow
		}
		any = true
	}
	if !any {
		return narrow
	}
	return super
}

// CPUActWindow is the CPU device's window: ActWindow's, but 32 for a model
// holding 2- or 3-bit weights (Q2_K, IQ1, IQ2, IQ3), whose int8 error at 256
// is several times that at 32. The cards keep ActWindow, so the CPU and a
// card agree on such a model within the coherence band, not token for token.
func CPUActWindow(types []quant.Type) int {
	for _, t := range types {
		switch t {
		case quant.Q2_K, quant.IQ1_S, quant.IQ1_M, quant.IQ2_XXS, quant.IQ2_XS, quant.IQ2_S, quant.IQ3_XXS, quant.IQ3_S:
			return 32
		}
	}
	return ActWindow(types)
}
