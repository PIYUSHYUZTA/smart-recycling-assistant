# Contributing to Smart Recycling Assistant

Thank you for your interest! You can help with a bug report, an idea or a pull request, and you don't need to know anything about machine learning for most of them.

## Report a bug or suggest something

Open an [issue](https://github.com/PIYUSHYUZTA/smart-recycling-assistant/issues/new/choose). For a bug, say what you did, what you expected and what happened instead.

A wrong answer is worth an issue too. Attach the photo and say what it shows. Everyone can see it, so only use photos that you took yourself, without people or addresses on them.

Found a security problem? Please [report it privately](https://github.com/PIYUSHYUZTA/smart-recycling-assistant/security/advisories/new) instead.

## Set up the project

Fork the repository on GitHub and clone your fork. Then follow the [quick start](README.md#quick-start) from step 2 on.

## Make a change

1. Pick an issue and write a short comment that you're working on it. Issues marked [good first issue](https://github.com/PIYUSHYUZTA/smart-recycling-assistant/labels/good%20first%20issue) need little knowledge of the project. For an idea of your own, open an issue first, so that we can agree on it before you spend time.
2. Create a branch, for example `git switch -c simpler-names`.
3. Keep to one topic. Two small pull requests are easier to check than a big one.
4. Try your change in the app. There are no automatic tests yet, so upload one photo that shows waste and one that doesn't. If you changed the webcam mode, start that as well.
5. Push your branch and open a pull request. Say what is different now and how you checked it. If the page looks different, add a screenshot.

## Improve the classifier

[Repeat the training](README.md#repeat-the-training) explains how to run the notebook. Results are only comparable if everyone plays by the same rules:

- Keep the parts in [notebooks/split.csv](notebooks/split.csv) as they are.
- Compare your ideas on the validation photos. Use the test photos once, at the very end.
- Write accuracy and macro F1 into the pull request. The network in the app reaches 82.0% and 0.82 on the test photos.

## Good to know

- If your change needs another package, mention it in the pull request. The online version has its own package list, in `pyproject.toml` and `uv.lock`.
- You may use AI tools. Please run the code yourself and make sure you can explain it.
- I'm a student and work on this in my free time, so an answer can take a few days.
- Your contribution will be published under the project's [AGPL-3.0 license](LICENSE).
