# Updating cpugrad

`deps/cpugrad` is a submodule: our [fork](https://github.com/IllusionFpv/cpugrad) of
[Mike Oliphant's cpugrad](https://github.com/mikeoliphant/cpugrad). Bolt pins one exact commit of it.

| Branch of the fork | What it is |
|---|---|
| `main` | a copy of Mike's `main`: fast-forward only, no commits of ours |
| `pnam-dev` | where we work and merge |
| `pnam` | stable, the one Bolt's `main` uses |

**Merge, never rebase, squash or force-push** `pnam-dev` and `pnam`: a commit pinned by an old Bolt must stay reachable, or that
version no longer builds. Merge often: small conflicts are easier.

## When Mike updates

In a clone of the fork, with `git remote add mike https://github.com/mikeoliphant/cpugrad`:

```
git fetch origin
git fetch mike
git push origin mike/main:main          # 1. main = Mike's; refused if it is not a fast-forward
git switch pnam-dev
git pull --ff-only
git merge mike/main                     # 2. solve the conflicts here
git submodule update --init --recursive
```

3. Before pushing, test the merge in Bolt: on a branch, check out the new commit in `deps/cpugrad` (with its submodules), build,
   and run what the CI runs: `tests/check_job.py` (plain, `--new`, `--train`) and `tests/regression.py`.
4. Push `pnam-dev`, then commit the new `deps/cpugrad` on the Bolt branch and open a pull request: the CI repeats the tests on
   Linux and builds on Windows. The fork comes first, or the CI cannot find the commit.
5. Try it on a real GPU, in 32 and 16 bit: speed and a short training. The CI has only a software Vulkan, so it says nothing about
   speed or about real drivers.
6. All good: `git push origin pnam-dev:pnam` (a fast-forward), then merge the pull request in Bolt.
7. Tag the commit `pnam` is now at, and push the tag. Whoever pins it (ParaNAM Trainer too) can then count on it, whatever happens to
   the branch:

   ```
   git tag -a pnam-v0.0.2 -m "cpugrad main up to <commit> (<date>), plus <what is ours>" pnam
   git push origin refs/tags/pnam-v0.0.2
   ```

   The last number goes up for Mike's updates and fixes, the middle one when something of ours changes. Never move or delete a tag.

## What to look at in a merge

Git does not report these:

- **Specialization constants.** Our 16-bit format (`FORMAT_CONSTANT(n)`) is always the last constant of a kernel. If Mike adds
  constants, `n` moves, in the shader and in the order of the `specialization` vector in C++.
- **Kernels with a 16-bit build** (`_h16`): new reads and writes of activations and gradients must go through `LoadAs`, `Load4As`,
  `StoreAs`, `Store4As`, or the 16-bit build reads the wrong data.
- **Recording slots.** Whatever sets `recording = Recording::None` in `GpuContext.h` must do it for `slots` too.
- **`regression.json`** is rewritten (`--write`) only when a change in the results is understood and wanted, never to make a merge pass.
