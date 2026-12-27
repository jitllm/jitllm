package jlm

import "sort"

// typeNames is the GGUF name of each container type, which is the vocabulary
// the rest of the world uses for them.
func typeNames() map[Type]string {
	return map[Type]string{
		TypeF32: "F32", TypeF16: "F16", TypeBF16: "BF16",
		TypeQ4: "Q4_0", TypeQ8: "Q8_0", TypeQ5: "Q5_0", TypeQ51: "Q5_1", TypeMX4: "MXFP4",
		TypeQ3S: "Q3_K", TypeQ4S: "Q4_K", TypeQ5S: "Q5_K", TypeQ6S: "Q6_K",
		TypeTQ2: "TQ2_0", TypeTQ2F: "TQ2_F32", TypeIQ4S: "IQ4_XS", TypeQ2S: "Q2_K",
		TypeIQ2XXS: "IQ2_XXS", TypeIQ2XS: "IQ2_XS", TypeIQ2S: "IQ2_S", TypeIQ3XXS: "IQ3_XXS", TypeIQ3S: "IQ3_S",
		TypeIQ1S: "IQ1_S", TypeIQ1M: "IQ1_M",
	}
}

// QuantName is the container's dominant weight type by element count,
// naming a second when it holds a fifth or more: "Q4_K" or "Q4_K + Q6_K".
func QuantName(es []Entry) string {
	count := map[Type]uint64{}
	for i := range es {
		e := &es[i]
		if e.NDim < 2 {
			continue // norms and biases: a rounding error, and never quantized
		}
		count[e.Type] += uint64(e.Rows()) * uint64(e.K())
	}
	type tc struct {
		t Type
		n uint64
	}
	var all []tc
	var total uint64
	for t, n := range count {
		all = append(all, tc{t, n})
		total += n
	}
	if total == 0 {
		return ""
	}
	sort.Slice(all, func(i, j int) bool { return all[i].n > all[j].n || all[i].n == all[j].n && all[i].t < all[j].t })
	name := func(t Type) string {
		if s, ok := typeNames()[t]; ok {
			return s
		}
		return t.String()
	}
	out := name(all[0].t)
	if len(all) > 1 && all[1].n*5 >= total {
		out += " + " + name(all[1].t)
	}
	return out
}

// Parameters is how many weights the entries hold, every tensor counted.
func Parameters(es []Entry) uint64 {
	var n uint64
	for i := range es {
		c := uint64(1)
		for d := 0; d < int(es[i].NDim) && d < len(es[i].Dims); d++ {
			c *= es[i].Dims[d]
		}
		n += c
	}
	return n
}
