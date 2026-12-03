# 6. Why we wait: a short history

Manuals seldom say why a thing is the way it is. This chapter does, because the
reasons behind tidewatch are short, and knowing them makes the rest of the
handbook easier to remember.

## The save that fired six times

The library began as forty lines inside a documentation tool. The tool rebuilt
a site whenever a page was saved, and it rebuilt it six times for every save.
Nobody had noticed while the site was small. When a rebuild reached four
seconds, a single keystroke combination meant twenty-four seconds of fans
spinning, and the last five rebuilds produced exactly what the first one had.

The first repair was the obvious one: ignore events that come within a tenth of
a second of the previous one. It worked for a week. Then someone used a
different editor, which saved by writing a temporary file and renaming it over
the original, and the tool rebuilt from a file that did not exist for a few
milliseconds. The second repair was a longer delay. The third was a list of
editors and their habits. By then the forty lines were four hundred, and they
lived in three other projects that had copied them, each with a different list.

What came out of that year was not cleverness but a rule: the watcher should
not report that a file is changing. It should report that a file has changed,
which is a different event and the only one a program can act on.

## Per path, not per folder

The early versions waited for the whole folder to go quiet. That is simple, and
it is wrong the first time two things happen at once. A log file that is
appended to every few milliseconds kept the folder permanently busy, and a page
saved next to it was never reported at all.

So the waiting moved to the path. Each file has its own clock, and a busy
neighbour cannot hold a quiet file back. This is the decision that most of the
design follows from, including the least loved one: because each path waits
alone, two files saved together may arrive in two batches a few milliseconds
apart. We tried to hide that and could not do it without bringing the busy
neighbour back.

## The file that never rests

Per-path waiting has the opposite failure. The log file itself, changing
forever, is never quiet and so is never reported. The answer is a second timer,
the maximum wait, that says: however restless a file is, report it once in a
while. People sometimes ask why there are two timers where one would be
simpler. One timer is simpler. It is also wrong for either the page or the log,
whichever one you did not tune it for.

## Why the callback gets a batch

Handing over one event at a time looks friendlier in an example and is worse in
every real program, because the first thing a real program does is collect
events until they stop coming, which is debouncing all over again, written by
someone with less time for it than we had. A batch says: this is everything
that has settled since we last spoke. A build tool can start one build. A sync
job can make one request.

## Why nothing throws

A watcher runs for days inside programs written by other people. An exception
that crosses from our thread into theirs, or from their callback into our loop,
ends the watching silently and is discovered a week later when someone asks why
the site is stale. So `start` returns its error, and an exception from a
callback is caught and dropped. We would rather lose one report than all of the
later ones. If your callback can fail, catch the failure there and decide what
it means; you know and we do not.

## What we left out

There is no polling mode you can ask for, no way to subscribe to only some
kinds of event, and no persistent record of what was seen before the program
started. Each of these was asked for and each was built at least once. Polling
hid real problems with the native interfaces until they surfaced in production.
Subscribing to kinds turned out to be one line in a callback. A persistent
record is a database, and you already have one you prefer.

A library like this is finished when there is nothing left to take away, and we
are not there yet. But the two timers, the batch and the single overflow event
have survived every attempt to remove them, and that is why this handbook
spends so many pages on so few ideas.
