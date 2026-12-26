package graph

import (
	"math"
)

// DrawArgs is a draw's sampler: its top-k (0 for none), 1/T, top-p and
// min-p, and its penalties with the window they count (nil where they are
// off).
type DrawArgs struct {
	TopK                int
	InvTemp, TopP, MinP float32
	// CutInvTemp is the 1/T the cuts read: InvTemp where the temperature
	// comes before them, 1 where it comes after.
	CutInvTemp float32
	// Typical is typical-p, off at 0 and at 1 or more. XTC is XTC's
	// threshold this draw, 0 for none; XTCMix the probability a
	// distribution mixes its cut in at.
	Typical, XTC, XTCMix float32
	// Sigma is top-n-sigma's n, off where not above 0: a draw with it runs
	// the cut's typical forms, top-k or not. DynRange and DynExp are the
	// dynamic temperature's range, off where not above 0, and exponent.
	Sigma, DynRange, DynExp float32
	// Mirostat is a Mirostat draw's version, 0 for none, with its tau, eta
	// and mu; Mu receives the next mu.
	Mirostat         int
	MiroTau, MiroEta float32
	MiroMu           float32
	Mu               *float32
	Penalty          Penalties
	Window           []float32
	// Dry is each token's DRY exponent plus one, 0 where DRY leaves it, nil
	// for none: a marked token falls by DryMult times
	// e to DryLogBase times the exponent (graph.SampleStage).
	Dry                 []float32
	DryMult, DryLogBase float32
	// Infill runs the fill-in-the-middle draw over the survivors before the
	// draw, at a top-k of at most InfillMaxK.
	Infill bool
}

// DrawForm is the composed draw a sampled draw over a row of n logits runs
// (HeadDevice.Draw): the walk over the SampleMaxK best (graph.SampleWalk),
// the row's (graph.SampleRow), or the cut's (graph.SampleCut) with its
// typical and top-k variants. Mirostat and infill draws are none of these.
type DrawForm uint8

const (
	DrawWalk DrawForm = iota
	DrawRow
	DrawCut
	DrawCutTyp
	DrawCutK
	DrawCutKTyp
	// DrawForms is how many forms there are.
	DrawForms
)

// DrawWords is the most words a draw's form reads past its row (CutWords).
const DrawWords = 12

// Ext is a's typical-p and XTC's threshold as the forms read them, +Inf
// where off, and whether the draw takes a cut's typical form: either is on,
// or top-n-sigma or a dynamic temperature is.
func (a *DrawArgs) Ext() (typ, xtc float32, on bool) {
	typ, xtc = float32(math.Inf(1)), float32(math.Inf(1))
	if a.Typical > 0 && a.Typical < 1 {
		typ, on = a.Typical, true
	}
	if a.XTC > 0 {
		xtc, on = a.XTC, true
	}
	return typ, xtc, on || a.Sigma > 0 || a.DynRange > 0
}

// Form is the form a's sampled draw over n logits runs, false for a
// Mirostat or an infill draw.
func (a *DrawArgs) Form(n int) (DrawForm, bool) {
	if a.Mirostat != 0 || a.Infill {
		return 0, false
	}
	topK := a.TopK > 0 && a.TopK < n
	if topK && a.TopK <= SampleMaxK && a.Sigma <= 0 {
		return DrawWalk, true
	}
	_, _, typOn := a.Ext()
	switch {
	case topK && typOn:
		return DrawCutKTyp, true
	case topK:
		return DrawCutK, true
	case typOn:
		return DrawCutTyp, true
	case a.MinP > 0 || a.TopP < 1:
		return DrawCut, true
	}
	return DrawRow, true
}

// CutWords is a's words for its form f at the uniform u, mix the
// probability XTC's cut mixes in at (graph.SampleRow's sample.row,
// SampleCut's sample.cut): the row's 1/T and u, or the cut's 1/T, top-p,
// min-p and u, then k for a top-k form, top-n-sigma's n, typical-p, XTC's
// threshold, mix and the dynamic temperature for a typical one, and the
// cuts' 1/T last. The walk's are not these.
func (a *DrawArgs) CutWords(f DrawForm, u, mix float32) (w [DrawWords]float32) {
	typ, xtc, _ := a.Ext()
	switch f {
	case DrawRow:
		w[0], w[1] = a.InvTemp, u
	case DrawCutKTyp:
		w = [DrawWords]float32{a.InvTemp, a.TopP, a.MinP, u, float32(a.TopK), a.Sigma, typ, xtc, mix, a.DynRange, a.DynExp, a.CutInvTemp}
	case DrawCutK:
		w = [DrawWords]float32{a.InvTemp, a.TopP, a.MinP, u, float32(a.TopK), a.CutInvTemp}
	case DrawCutTyp:
		w = [DrawWords]float32{a.InvTemp, a.TopP, a.MinP, u, a.Sigma, typ, xtc, mix, a.DynRange, a.DynExp, a.CutInvTemp}
	case DrawCut:
		w = [DrawWords]float32{a.InvTemp, a.TopP, a.MinP, u, a.CutInvTemp}
	}
	return w
}

// Penalties are a draw's penalties over the tokens its window holds: the
// repeat penalty once a token (1 is none), then presence once a token and
// frequency once a count subtracted (0 is none).
type Penalties [3]float32

// NoPenalties leaves every logit as it is.
func NoPenalties() Penalties { return Penalties{1, 0, 0} }

// Off reports whether p leaves every logit as it is, whatever the window
// holds.
func (p Penalties) Off() bool { return p == NoPenalties() }
