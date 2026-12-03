# 2. What the operating system can tell you

You do not choose a backend. tidewatch picks the one that belongs to the
platform it was built for, and the choice is not configurable on purpose: there
is one good notification interface on each system, and the others are worse in
ways that only show up in production. What you can choose is how much you rely
on the things each system is good at. This chapter is about those differences,
told from the point of view of someone deciding whether a feature will hold up.

## Windows

Windows is the easy one. A single request covers a whole tree, the kernel does
the recursion, and renames arrive as a pair that the library joins into one
`renamed` event with both names. If your program cares about renames, moving a
file out of an inbox for instance, Windows gives you the cleanest picture of the
three.

The price is a buffer. Notifications are written into a block of memory that we
hand to the kernel, and when a burst is larger than the block the kernel gives
up and says only that something was lost. tidewatch reports that as an
`overflow` event. It does not happen in ordinary use, but an unzip of ten
thousand files into a watched folder can do it. Treat `overflow` as "look at
the folder again", never as an error to log and forget.

## Linux

On Linux there is no such thing as watching a tree. The kernel watches one
directory at a time, so the library walks the tree when it starts, asks for each
directory in turn, and keeps asking as new directories appear. This works well
and it is fast, but it has a consequence you should know before you point it at
a large checkout: every directory costs one watch, and the number of watches a
user may hold is a system setting. A tree of forty thousand directories will not
start on a machine with the stock limit. Chapter 5 says what to do about it.

Renames inside the tree are paired, as on Windows. A file moved out of the tree
is a removal, and one moved in is a creation, because the kernel tells us only
about the half we are watching.

## macOS

macOS has the most comfortable interface and the least precise one. A single
stream covers the tree, it survives the tree being reorganised, and it costs
almost nothing however large the tree is. In exchange it does not pair renames.
A renamed file is reported as created if the path exists afterwards and as
removed if it does not, so a move shows up as two unrelated events. If your
program must follow a file across a rename on macOS, keep your own record of
sizes and modification times and match the two halves yourself.

When the stream cannot be started at all, which happens to sandboxed programs
that have not been granted the volume, the library falls back to an older
interface that polls with open descriptors. It is slower and it is limited in
how many files it can hold open, so think of it as a way to keep working, not as
a mode to plan around. You can ask the watcher which backend it ended up with.

## Network shares and other things that are not disks

Every one of these interfaces reports what the local kernel did. A change made
on another machine to a folder you have mounted over SMB or NFS did not pass
through your kernel, and whether you hear about it depends on the server, the
protocol version and the mount options. Sometimes it works. It is never
something to promise a user.

Our advice for a watched folder on a network share is plain: do not rely on
notifications there. Watch it if you like, because the events that do arrive
are still useful, but also rescan the folder on a timer, every 30 seconds for
an ordinary sync job, and treat the rescan as the source of truth. The same
advice holds for folders inside containers that are mounted from the host, and
for cloud-drive folders whose files are placeholders until they are opened.

## A short way to decide

If you need renames as renames, test on macOS first, because that is where you
will have to do the work yourself. If your trees are very large, test on Linux
first, because that is where the limits are. If your folders live on another
machine, add the rescan before you write anything else.
