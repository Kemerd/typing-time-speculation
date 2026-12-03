# 5. When something is wrong

This chapter is organised by what you see, not by what causes it. Find the
symptom, read the section, and try the first suggestion before the second; they
are in the order that most often turns out to be right.

## The watcher will not start

`start` returns an error and `describe()` gives you a sentence. Read it; it
names the cause more often than not.

On Linux the commonest cause by far is the watch limit. The message mentions
`fs.inotify.max_user_watches`, and the next section is about it. On macOS a
sandboxed program that was never granted the folder will fail to open its
stream; the library then tries its fallback, and if you were given an error at
all, both attempts failed, which means the folder is not readable by you. On
Windows a path that does not exist and a path you may not read produce
different messages, so check which one you have before changing permissions.

## Events go missing on Linux

You save a file deep in the tree and nothing happens, while files near the top
work. This is the watch limit again, met while the program was already running:
the directories that existed at the start were covered and the newer ones could
not be added.

Raise the limit. The setting is `fs.inotify.max_user_watches`, and a value of
524288 is what large editors ask their users to set, so it is a safe choice:

```
sudo sysctl fs.inotify.max_user_watches=524288
```

That lasts until the next restart. To keep it, put the same line, without
`sudo sysctl`, in a file under `/etc/sysctl.d/`. Then restart your program; a
running watcher does not go back for the directories it missed.

If the limit is not the cause, look at your filters. A pattern anchored at the
wrong folder excludes more than you meant, and chapter 4 shows how to test one.

## You receive an `overflow` event

Something changed faster than it could be recorded, either in the operating
system's own queue or among the paths waiting in the debouncer. Nothing is
broken, but you no longer know what changed. Look at the folder again as if
your program had just started. A program that treats `overflow` as "rescan"
is correct on every platform; a program that ignores it will sooner or later
miss a file.

If overflows are frequent, something busy is inside your watched tree: build
output, a dependency folder, a cache. Move the root of the watch so that it is
outside. Excluding it with a pattern is not enough, for the reason given at the
end of chapter 4.

## The same file is reported twice

Two reports a little apart mean the quiet window is shorter than the pause in
the middle of your editor's save. Measure the burst as chapter 3 describes and
raise the window to cover it. Two reports at the same instant with different
kinds, a `created` followed by a `modified`, mean the file was written in two
steps that the debouncer is not allowed to merge; that is correct, and your
callback should be prepared for it.

## Events arrive late

A steady delay of about a second on a file that is being written continuously
is the maximum wait doing its job. A delay on an ordinary save means the quiet
window is longer than you need; lower it. If the delay is irregular, look at
your callback: it runs on the watcher's own thread, and while it is busy
nothing else is delivered.

## A rename shows up as a delete and a create

On macOS that is all the system tells us, and chapter 2 explains what to do
about it. On Windows and Linux it means the file moved into or out of the
watched tree, so only one half of the move was visible.

## Nothing works on a network share

That is expected, and chapter 2 has the advice: rescan on a timer and treat the
notifications as a bonus.

## Asking for help

If none of this fits, run the command line tool on the same folder with
`--json` and keep the output. A report that includes it, the name of the
backend the watcher chose and the two timer settings can usually be answered in
one reply. A report without them usually cannot.
