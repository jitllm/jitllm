package device

// FailCause says what kind of refusal the device's last call was. Only a
// fault moves work: a block whose kernel did not build is missing work to
// write, and no move gives it a kernel.
type FailCause uint8

const (
	// FailDecline is a refusal that names a limit: a width, a setting.
	FailDecline FailCause = iota
	// FailRoom is a decline for room: the device holds no page for the
	// call's history now, and may once other sequences give theirs back.
	FailRoom
	// FailBuild is a kernel that did not build on the device: its form, its
	// lowering, its compile or its link.
	FailBuild
	// FailFault is the device itself failing: a driver error, a device lost.
	FailFault
)

func (c FailCause) String() string {
	switch c {
	case FailRoom:
		return "room"
	case FailBuild:
		return "build"
	case FailFault:
		return "fault"
	}
	return "decline"
}
