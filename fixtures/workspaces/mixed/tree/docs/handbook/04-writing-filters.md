# 4. Saying which files you mean

A watcher that reports everything is rarely what anyone wants. A source tree
holds build output, a notes folder holds the editor's swap files, and a project
of any size holds a dependency folder with more files in it than everything you
wrote yourself. Filters are how you say which changes are yours.

## Two lists

`WatchOptions` has an `include` list and an `exclude` list. A path is reported
when it matches something in `include` and nothing in `exclude`. An empty
`include` list means "everything", so the common case, watch it all except a few
folders, needs only excludes:

```cpp
opts.exclude = {"build/**", ".git/**", "**/*.tmp"};
```

Excludes always win. There is no way to exclude a folder and then include one
file inside it, and we have no plans to add one: every scheme for it that we
tried made the rules harder to predict than the problem was worth. If you need
that, watch the folder and drop the events you do not want in your callback.

## The patterns

Patterns are matched against the path relative to the folder you are watching,
with forward slashes on every platform. A pattern written on Windows works
unchanged on Linux. Four things have a special meaning:

- `*` matches any run of characters inside one path component. `*.md` matches
  `notes.md` and does not match `drafts/notes.md`.
- `?` matches exactly one character.
- `[a-z]` matches one character from the set or range.
- `**` matches any number of whole components, including none. `src/**/x.cpp`
  matches `src/x.cpp` as well as `src/a/b/x.cpp`.

That last rule surprises people in both directions, so it is worth saying
twice: `**` can match nothing. `**/*.cpp` therefore matches a `.cpp` file at the
top of the tree too, which is nearly always what was meant.

## Recipes

Only the source files of a C++ project:

```cpp
opts.include = {"**/*.cpp", "**/*.hpp", "**/CMakeLists.txt"};
opts.exclude = {"build/**", "out/**"};
```

A notes folder, without what editors leave behind:

```cpp
opts.include = {"**/*.md", "**/*.txt"};
opts.exclude = {"**/.#*", "**/*~", "**/*.swp"};
```

Everything in one folder and nothing below it: do not use a pattern for this.
Set `recursive` to false. On Linux this also saves a watch per directory, which
a pattern cannot do, because a filter is applied after the operating system has
already told us about the change.

## What a filter does not save you

That last point matters more than it looks. Filtering happens in the library,
after the notification has arrived. An excluded folder still costs a watch on
Linux and still fills the buffer on Windows. If a dependency folder is so busy
that it causes overflows, excluding it stops the events from reaching you, but
not the overflows. The cure then is to watch a narrower root: start the watcher
on `src` instead of on the project folder, or start two watchers on the two
folders you care about.

## Testing a pattern

The command line tool takes the same patterns, so you can try one before it goes
into code. Quote it, or your shell will expand it first:

```
tidewatch . --include "**/*.md" --exclude "drafts/**"
```

Save a file that should match and one that should not. It takes a minute and it
is the only reliable way to find out that a pattern was anchored at the wrong
folder.
