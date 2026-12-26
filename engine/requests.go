package engine

// RequestDevice is a device whose blocks read the step's request words
// (composer.TableRequest): a marker head's question type. req holds for
// every call that follows until the next SetRequest.
type RequestDevice interface {
	SetRequest(req []uint32)
}
