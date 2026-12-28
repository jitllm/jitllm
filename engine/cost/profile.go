package cost

// Profile is what is known of a hardware model, as a probe measured it on
// one or as the figures its runtime and its architecture's vendor state
// derive it (Derive): data any node can price that hardware with, ahead of
// sending it work, without the device, its runtime or its compiler. Source
// says which: "probe" for a measurement, "derived" and where its memory
// rate came from for a derivation (Profile.Derived).
//
// Arch is the architecture its runtime names, as backend.ArchOf keys it,
// where one was recorded: what the documented figures of the hardware are
// read under (the generator's -restate).
type Profile struct {
	Name   string
	API    string
	Arch   string
	Source string
	Device Device
}
