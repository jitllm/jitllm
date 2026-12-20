package jlm

// MotionTemplate names the vocabulary's template a motion's prompt is
// rendered through, the caller's text as text, before the text model reads
// it.
const MotionTemplate = "motion"

// MotionOutput is one of the arrays a motion's readout row holds, in this
// order, each its width a frame.
type MotionOutput uint8

const (
	MotionSmoothRoot   MotionOutput = iota // the smoothed root's position, 3
	MotionHeading                          // the global root's heading as cos, sin: 2
	MotionFootContacts                     // each foot contact, 1 or 0: 4
	MotionGlobalRots                       // each joint's global rotation, row-major: 9 a joint
	MotionLocalRots                        // each joint's rotation in its parent's frame: 9 a joint
	MotionPosedJoints                      // each joint's position: 3 a joint
	MotionRootPosition                     // the root joint's position: 3
	MotionOutputs
)

// Width is the output's elements a frame at j joints.
func (o MotionOutput) Width(j int) int {
	switch o {
	case MotionSmoothRoot, MotionRootPosition:
		return 3
	case MotionHeading:
		return 2
	case MotionFootContacts:
		return 4
	case MotionGlobalRots, MotionLocalRots:
		return 9 * j
	case MotionPosedJoints:
		return 3 * j
	}
	return 0
}

// Offset is where the output starts in a readout row at j joints.
func (o MotionOutput) Offset(j int) int {
	n := 0
	for k := MotionOutput(0); k < o; k++ {
		n += k.Width(j)
	}
	return n
}

// The motion denoiser's roles. A block's are stored at its tower block's
// index; the seam's (the root stage's output and the body stage's local
// root input) at the body stage's first block's; the rest in the dense
// region, the root stage's and the body stage's each a role of its own.
const (
	RoleMQ      Role = 1100
	RoleMQB     Role = 1101
	RoleMK      Role = 1102
	RoleMKB     Role = 1103
	RoleMV      Role = 1104
	RoleMVB     Role = 1105
	RoleMOut    Role = 1106
	RoleMOutB   Role = 1107
	RoleMUp     Role = 1108
	RoleMUpB    Role = 1109
	RoleMDown   Role = 1110
	RoleMDownB  Role = 1111
	RoleMNorm1  Role = 1112
	RoleMNorm1B Role = 1113
	RoleMNorm2  Role = 1114
	RoleMNorm2B Role = 1115

	// The seam: the root stage's output linear, the global root's stats
	// (the std with its epsilon), the local root's, and the body stage's
	// input linear's local root columns.
	RoleMRootOut   Role = 1116
	RoleMRootOutB  Role = 1117
	RoleMRootMean  Role = 1118
	RoleMRootStd   Role = 1119
	RoleMLocalMean Role = 1120
	RoleMLocalStd  Role = 1121
	RoleMLocalIn   Role = 1122

	// Each stage's entry: the text feature's linear, the timestep's two,
	// the heading's, and the input linear's motion columns (the body's past
	// the global root); the body stage's output linear.
	RoleMRText   Role = 1130
	RoleMRTextB  Role = 1131
	RoleMRTime1  Role = 1132
	RoleMRTime1B Role = 1133
	RoleMRTime2  Role = 1134
	RoleMRTime2B Role = 1135
	RoleMRHead   Role = 1136
	RoleMRHeadB  Role = 1137
	RoleMRIn     Role = 1138
	RoleMRInB    Role = 1139
	RoleMBText   Role = 1140
	RoleMBTextB  Role = 1141
	RoleMBTime1  Role = 1142
	RoleMBTime1B Role = 1143
	RoleMBTime2  Role = 1144
	RoleMBTime2B Role = 1145
	RoleMBHead   Role = 1146
	RoleMBHeadB  Role = 1147
	RoleMBIn     Role = 1148
	RoleMBInB    Role = 1149
	RoleMBOut    Role = 1150
	RoleMBOutB   Role = 1151

	// The tables, F32: the sinusoidal positions (a row a position), the
	// schedule (row 0 one, row 1+t the base schedule's cumulative alpha at
	// t), a frame's stats (the global root's then the body's; the std with
	// its epsilon) and each joint's rest offset from its parent.
	RoleMPos      Role = 1160
	RoleMSchedule Role = 1161
	RoleMMean     Role = 1162
	RoleMStd      Role = 1163
	RoleMBones    Role = 1164
)

func motionRoleName(r Role) (string, bool) {
	switch r {
	case RoleMQ:
		return "m.attn_q", true
	case RoleMQB:
		return "m.attn_q.bias", true
	case RoleMK:
		return "m.attn_k", true
	case RoleMKB:
		return "m.attn_k.bias", true
	case RoleMV:
		return "m.attn_v", true
	case RoleMVB:
		return "m.attn_v.bias", true
	case RoleMOut:
		return "m.attn_out", true
	case RoleMOutB:
		return "m.attn_out.bias", true
	case RoleMUp:
		return "m.ffn_up", true
	case RoleMUpB:
		return "m.ffn_up.bias", true
	case RoleMDown:
		return "m.ffn_down", true
	case RoleMDownB:
		return "m.ffn_down.bias", true
	case RoleMNorm1:
		return "m.norm1", true
	case RoleMNorm1B:
		return "m.norm1.bias", true
	case RoleMNorm2:
		return "m.norm2", true
	case RoleMNorm2B:
		return "m.norm2.bias", true
	case RoleMRootOut:
		return "m.root_out", true
	case RoleMRootOutB:
		return "m.root_out.bias", true
	case RoleMRootMean:
		return "m.root_mean", true
	case RoleMRootStd:
		return "m.root_std", true
	case RoleMLocalMean:
		return "m.local_mean", true
	case RoleMLocalStd:
		return "m.local_std", true
	case RoleMLocalIn:
		return "m.local_in", true
	case RoleMRText:
		return "m.root.text", true
	case RoleMRTextB:
		return "m.root.text.bias", true
	case RoleMRTime1:
		return "m.root.time1", true
	case RoleMRTime1B:
		return "m.root.time1.bias", true
	case RoleMRTime2:
		return "m.root.time2", true
	case RoleMRTime2B:
		return "m.root.time2.bias", true
	case RoleMRHead:
		return "m.root.heading", true
	case RoleMRHeadB:
		return "m.root.heading.bias", true
	case RoleMRIn:
		return "m.root.in", true
	case RoleMRInB:
		return "m.root.in.bias", true
	case RoleMBText:
		return "m.body.text", true
	case RoleMBTextB:
		return "m.body.text.bias", true
	case RoleMBTime1:
		return "m.body.time1", true
	case RoleMBTime1B:
		return "m.body.time1.bias", true
	case RoleMBTime2:
		return "m.body.time2", true
	case RoleMBTime2B:
		return "m.body.time2.bias", true
	case RoleMBHead:
		return "m.body.heading", true
	case RoleMBHeadB:
		return "m.body.heading.bias", true
	case RoleMBIn:
		return "m.body.in", true
	case RoleMBInB:
		return "m.body.in.bias", true
	case RoleMBOut:
		return "m.body.out", true
	case RoleMBOutB:
		return "m.body.out.bias", true
	case RoleMPos:
		return "m.pos", true
	case RoleMSchedule:
		return "m.schedule", true
	case RoleMMean:
		return "m.mean", true
	case RoleMStd:
		return "m.std", true
	case RoleMBones:
		return "m.bones", true
	}
	return "", false
}

func motionRole(r Role) bool {
	_, ok := motionRoleName(r)
	return ok
}

// motionMatrix is the motion roles a program multiplies by, every one F32
// as the publisher's checkpoint holds it; the rest are vectors and tables.
func motionMatrix(r Role) bool {
	switch r {
	case RoleMQ, RoleMK, RoleMV, RoleMOut, RoleMUp, RoleMDown, RoleMRootOut, RoleMLocalIn,
		RoleMRText, RoleMRTime1, RoleMRTime2, RoleMRHead, RoleMRIn,
		RoleMBText, RoleMBTime1, RoleMBTime2, RoleMBHead, RoleMBIn, RoleMBOut:
		return true
	}
	return false
}

// motionExpanded is Role.Expanded for the motion roles: the vectors.
func motionExpanded(r Role) bool {
	return motionRole(r) && !motionMatrix(r) && r != RoleMPos && r != RoleMSchedule
}
