# Print the requested line range with cat -n numbering under a shared file lock.
use strict;
use warnings;
use Errno qw(ENOENT);
use Fcntl qw(O_RDONLY O_NONBLOCK LOCK_SH);

# Status 3 means missing and 4 means non-regular; tools.rs translates both.
my ($path, $start, $end) = @ARGV;
$start //= 1;
$end //= 0;
sub reject_special { print STDERR "read: not a regular file: $path"; exit 4 }
reject_special() if stat($path) && !-f _;
sysopen(my $file, $path, O_RDONLY | O_NONBLOCK) or do {
    exit 3 if $! == ENOENT;
    warn "read: cannot open $path: $!\n";
    exit 1;
};
-f $file or reject_special();
binmode($file);
flock($file, LOCK_SH) or do { warn "read: cannot lock $path: $!\n"; exit 1 };

while (<$file>) {
    printf "%6d\t%s", $., $_ if $. >= $start;
    exit if $end && $. >= $end;
}
if (!$.) {
    # <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/read-text.ts#L15>
    print "<system-reminder>Warning: the file exists but the contents are empty.</system-reminder>\n";
}
