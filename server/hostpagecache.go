package server

import (
	"context"

	"connectrpc.com/connect"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/sched"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// SetHostPageCache resizes the process's host page cache. A smaller size
// gives the memory back now, a page a reader holds at its release.
func (s *PlacementService) SetHostPageCache(ctx context.Context, req *connect.Request[v1.SetHostPageCacheRequest]) (*connect.Response[v1.SetHostPageCacheResponse], error) {
	size, err := memOfPageCacheSize(req.Msg.Size)
	if err != nil {
		return nil, err
	}
	pc := s.E.HostPageCache()
	pc.SetSize(size)
	return connect.NewResponse(&v1.SetHostPageCacheResponse{Cache: pbHostPageCache(pc.Stats())}), nil
}

func memOfPageCacheSize(sz *v1.HostPageCacheSize) (sched.Mem, error) {
	switch v := sz.GetSize().(type) {
	case *v1.HostPageCacheSize_Off:
		return sched.Mem{}, nil
	case *v1.HostPageCacheSize_Auto:
		return sched.Auto(), nil
	case *v1.HostPageCacheSize_Bytes:
		return sched.Bytes(v.Bytes), nil
	case *v1.HostPageCacheSize_Percent:
		if !(v.Percent > 0 && v.Percent <= 100) {
			return sched.Mem{}, invalid("set host page cache: %v%% is not a share of the host's memory; want one above 0 and at most 100", v.Percent)
		}
		return sched.Percent(v.Percent), nil
	}
	return sched.Mem{}, invalid("set host page cache: no size; set off, auto, bytes or percent")
}

func pbPageCacheSize(m sched.Mem) *v1.HostPageCacheSize {
	switch {
	case m.Auto:
		return &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Auto{Auto: true}}
	case m.Share():
		return &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Percent{Percent: m.Percent}}
	case m.Bytes > 0:
		return &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Bytes{Bytes: m.Bytes}}
	}
	return &v1.HostPageCacheSize{Size: &v1.HostPageCacheSize_Off{Off: true}}
}

func pbHostPageCache(st engine.PageCacheStats) *v1.HostPageCache {
	c := st.Counts
	out := &v1.HostPageCache{
		Size:                 pbPageCacheSize(st.Size),
		Hits:                 c.Hits,
		HitBytes:             uint64(c.HitBytes),
		Reads:                c.Misses,
		ReadBytes:            uint64(c.MissBytes),
		ReadAgainBytes:       uint64(c.RereadBytes),
		Admitted:             c.Admitted,
		Refused:              c.Refused,
		Evicted:              c.Evicted,
		ReadAhead:            c.ReadAhead,
		HalfLifeMillis:       st.HalfLife.Milliseconds(),
		ColdestHeldPerSecond: st.ColdestHeld,
		HottestOutPerSecond:  st.HottestOut,
	}
	for _, p := range st.Pools {
		loc := p.Loc.Device
		if loc == "" {
			loc = "host"
		}
		out.Pools = append(out.Pools, &v1.HostPageCachePool{Location: loc, EffectiveBytes: p.Effective,
			HeldBytes: p.Held, LockedBytes: p.Locked, CeilingBytes: p.Ceiling, InstanceBytes: p.Instances,
			ReservedBytes: p.Reserved})
	}
	return out
}
