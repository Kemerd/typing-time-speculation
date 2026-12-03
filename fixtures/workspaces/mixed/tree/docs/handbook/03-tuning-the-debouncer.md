# 3. Tuning the two timers

Almost every question we get about tidewatch is a question about time. Events
arrive too early and the file is still half written. Events arrive too late and
the page takes a second to reload. A file that never stops changing never
arrives at all. All of these are settled by two numbers, and this chapter is
about choosing them.

## The quiet window

The quiet window is how long a path must be left alone before we tell you about
it. Every new change to the same path starts the wait again. The default is
75 ms, which is long enough to swallow the flurry an editor produces when it
saves and short enough that a person does not notice it.

Think about what your program does when the event arrives, because that decides
which way to move the number.

If the reaction is cheap and a person is watching, go lower. A live-reload
server for a web page feels sluggish at the default, and 40 ms is a good value
for it: a browser refresh costs little, and the occasional double refresh is
better than a pause after every save.

If the reaction is expensive, go higher. For a build tool that watches a source
tree we recommend a quiet window of 150 ms. A formatter that runs on save, a
code generator and a version control operation each touch many files in a row,
and a build that starts in the middle of that will be thrown away. A slightly
later start is much cheaper than a wasted one.

If the files are large and written slowly, a download or a video export, no
quiet window is long enough to be sure, and you should not try to make it so.
Use the event as a hint and check that the file is complete some other way: a
final rename by the program that writes it is the usual trick.

## The maximum wait

The quiet window alone has a flaw. A path that changes more often than the
window, a log file for instance, would never go quiet and so would never be
reported. The maximum wait is the cure: however busy a path is, it is delivered
once this long has passed since the first change we held back. The default is
1000 ms.

Most programs never need to touch it. Raise it when a report is expensive and
freshness does not matter; a log shipper that uploads what has been appended is
well served by a maximum wait of 5000 ms, because five seconds of delay costs
nothing and five uploads a second cost a great deal. Lower it only together
with the quiet window, and keep it at least four times as long. When the two
numbers are close, a busy path is cut into many small reports and the debouncer
is doing no work for you.

## Reading the numbers off a real folder

Do not guess. Run the command line tool on the folder with the quiet window set
very low and watch what one save produces:

```
tidewatch src --quiet-ms 1 --json
```

Count the events for a single save and look at how far apart they are. The gap
between the first and the last is the burst your quiet window has to cover; add
half again for a slow day. Editors differ far more than you would expect. Some
write the file in place, some write a temporary file and rename it over the
original, and some do both and then touch the folder for good measure.

## When too much is pending

There is a third number, and you will probably never change it. The debouncer
remembers one entry for each path that is waiting. If more paths are waiting at
once than the limit allows, it stops remembering and hands you a single
`overflow` event instead, which means "too much happened; look at the folder
yourself". This is a safety valve for the day someone unpacks an archive into a
watched tree. If you see overflows in ordinary use, the answer is a tighter
filter, not a larger limit: chapter 4 shows how to stop watching build output
and dependency folders, which is where such floods come from.

## A table to start from

| Program | Quiet window | Maximum wait |
|---|---|---|
| Live reload for a web page | 40 ms | default |
| Editor plugin, linter | default | default |
| Build tool on a source tree | 150 ms | default |
| Sync or backup job | 500 ms | 5000 ms |
| Log shipper | default | 5000 ms |

Start there, measure with the tool, and change one number at a time.
