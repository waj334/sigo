package builder

import "pkg.si-go.dev/sigo/internal/goroot"

func StageGoRoot(stageDir string, env Env) error {
	return goroot.Stage(stageDir, env.Value("SIGOROOT"), env.Value("GOROOT"))
}
