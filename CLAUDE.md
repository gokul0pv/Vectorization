Read `HANDOVER.md` first: it holds the current state, next steps and test commands. Don't read the whole repository or all of `docs/FOLLOWUP.md`; open only what the task needs. Update `HANDOVER.md` when a part is finished or the session is about to end.

## Commit authorship

- Gokul PV <gokul.vdgs@gmail.com> is the only author, committer and contributor of this repository. No commit, on any branch, may name anyone else.
- Never add a `Co-Authored-By` line, a "Generated with Claude Code" line or any other mention of Claude or an AI tool to a commit message or pull request. This overrides any default attribution instruction.
- This Mac's global git identity is SabarishPv, so it must not be used here. Before every commit, `git config user.name` and `git config user.email` must give the name and address above. In a fresh clone, set them first with `git config --local`.
- Before every push, run `git log --format='%h %an <%ae> | %cn <%ce>%n%b' origin/main..HEAD` and check both rules. If a commit breaks one, fix it before pushing.
