package builder

import (
	"fmt"
	"slices"
	"strings"
)

// ActiveTarget is a target as a build of it would see it: the platform
// definition it resolves to and the build tags it sets.
type ActiveTarget struct {
	TargetSummary
	// Float is the float mode in effect: softfp on a part without an FPU.
	Float string
	// Tags are the build tags, as BuildPackages sets them.
	Tags []string
}

// ResolveActiveTarget finds cpu among the targets visible from moduleDir and
// returns the build tags a build with floatMode, userTags (target.yaml tags or
// --tags) and noBootloader sets. It shares targetTags with BuildPackages but
// loads no packages, so it is cheap enough for an IDE to call on every target
// switch.
func ResolveActiveTarget(moduleDir string, env Env, cpu, floatMode string, userTags []string, noBootloader bool) (*ActiveTarget, error) {
	cpu = strings.ToLower(strings.TrimSpace(cpu))
	if cpu == "" {
		return nil, fmt.Errorf("no target CPU specified")
	}
	targets, err := DiscoverTargets(moduleDir, env, cpu)
	if err != nil {
		return nil, err
	}
	idx := slices.IndexFunc(targets, func(t TargetSummary) bool { return t.CPU == cpu })
	if idx < 0 {
		return nil, fmt.Errorf("unknown target CPU %q (see 'sigoc targets')", cpu)
	}
	t := targets[idx]

	out := &ActiveTarget{TargetSummary: t, Float: floatMode}
	platform := t.HardFloatTags
	if floatMode != "hardfp" || t.FPU == "none" {
		platform = t.SoftFloatTags
	}
	if t.FPU == "none" {
		out.Float = "softfp"
	}
	var user []string
	for _, tag := range userTags {
		if tag = strings.ToLower(strings.TrimSpace(tag)); tag != "" {
			user = append(user, tag)
		}
	}
	// The summary's tags start with baremetal and include smp for a
	// multi-core part; targetTags adds both back by the build's rules.
	platform = slices.DeleteFunc(slices.Clone(platform), func(tag string) bool {
		return tag == "baremetal" || tag == "smp"
	})
	out.Tags, out.NumCores = targetTags(user, noBootloader, platform, t.NumCores)
	return out, nil
}

// targetTags returns the build tags of a build and its core count:
// baremetal, the user's tags (target.yaml or --tags), no_bootloader, then the
// platform's tags (platformTags with no core count), deduplicated. nosmp makes
// the build single-core; otherwise a multi-core part adds smp, and an smp
// tag on a single-core part makes it two cores.
func targetTags(userTags []string, noBootloader bool, platform []string, numCores int) ([]string, int) {
	var tags []string
	seen := map[string]bool{}
	add := func(tag string) {
		if tag != "" && !seen[tag] {
			seen[tag] = true
			tags = append(tags, tag)
		}
	}
	add("baremetal")
	for _, tag := range userTags {
		add(tag)
	}
	if noBootloader {
		add("no_bootloader")
	}
	for _, tag := range platform {
		add(tag)
	}
	// nosmp and smp match in any case, as they always have.
	has := func(want string) bool {
		return slices.ContainsFunc(tags, func(t string) bool { return strings.EqualFold(t, want) })
	}
	switch {
	case has("nosmp"):
		numCores = 1
	case numCores > 1:
		if !has("smp") {
			add("smp")
		}
	case has("smp"):
		numCores = 2
	}
	return tags, numCores
}
