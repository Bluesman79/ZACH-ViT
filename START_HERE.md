# Publish zachvit 2.0.1

This documentation update is based on the GitHub v2.0.0 tag at bb5a04e. It changes README.md, the summary in pyproject.toml and the package version in zachvit/__init__.py.

## 1. Update GitHub

Go to [Upload files on main](https://github.com/Bluesman79/ZACH-ViT/upload/main). Open the GitHub folder inside this extracted directory. Drag its three entries into the browser together. Confirm that the paths are README.md, pyproject.toml and zachvit/__init__.py. Commit to main or merge the change via a pull request.

Use the commit message “Feature the NeurReps and MedMNIST papers in the zachvit 2.0.1 description”.

The patch is an alternative for Git users. From a clean checkout of v2.0.0, use `git apply --index /path/to/zachvit-2.0.1.patch` and review the staged diff before committing and pushing.

## 2. Publish the two new distributions to PyPI

Open a terminal inside the extracted zachvit-2.0.1-release folder. Use your existing ai-310 environment with Twine. If it is already active, skip the first line.

```bash
source "$HOME/Desktop/venvs/ai-310/bin/activate"
sha256sum -c SHA256SUMS.txt
python -m twine check --strict dist/*
```

After both checks pass, upload the two 2.0.1 files.

```bash
python -m twine upload --username __token__ dist/zachvit-2.0.1-py3-none-any.whl dist/zachvit-2.0.1.tar.gz
```

Enter your zachvit project token at the hidden prompt. Verify that [the default PyPI page](https://pypi.org/project/zachvit/) shows 2.0.1 and that both paper titles appear above Installation. The version-specific 2.0.0 page retains its original description.

## 3. Add the GitHub release

Create [a new release](https://github.com/Bluesman79/ZACH-ViT/releases/new) with tag v2.0.1 on the updated main commit. Paste RELEASE_NOTES.md and attach the two files from dist.

To install the published update, run `python -m pip install --upgrade zachvit` outside the source directory. Existing 2.0.0 users can keep their installed models.
