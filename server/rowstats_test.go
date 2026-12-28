package server

import (
	"os"
	"slices"
	"strconv"
)

// ratioMedian is the median of the per-round ratios r and their quartiles.
func ratioMedian(r []float64) (med, q1, q3 float64) {
	s := slices.Clone(r)
	slices.Sort(s)
	if len(s) == 0 {
		return 0, 0, 0
	}
	at := func(q float64) float64 { return s[int(q*float64(len(s)-1)+0.5)] }
	return at(0.5), at(0.25), at(0.75)
}

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

func medianOf[S any](s []S, f func(S) float64) float64 {
	v := make([]float64, len(s))
	for i, x := range s {
		v[i] = f(x)
	}
	slices.Sort(v)
	if len(v) == 0 {
		return 0
	}
	return v[len(v)/2]
}
