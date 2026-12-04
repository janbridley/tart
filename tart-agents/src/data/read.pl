# Print the requested line range with cat -n numbering under a shared file lock.
use strict;
use warnings;
use Errno qw(ENOENT);
use Fcntl qw(O_RDONLY O_NONBLOCK LOCK_SH);

# Status 3 means missing and 4 means non-regular; tools.rs translates both.
my ($path, $start, $end, $max_image_bytes) = @ARGV;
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

my $header;
defined(read($file, $header, 12)) or die "read: cannot read $path: $!\n";
if ($header =~ /\A(?:\x89PNG\r\n\x1a\n|\xff\xd8\xff|GIF8[79]a|RIFF.{4}WEBP)/s) {
    my $image = $header;
    while (length($image) <= $max_image_bytes) {
        my $offset = length($image);
        my $count = read($file, $image, $max_image_bytes + 1 - $offset, $offset);
        defined($count) or die "read: cannot read $path: $!\n";
        last if $count == 0;
    }
    if (length($image) > $max_image_bytes) {
        warn "read: image exceeds 10 MiB\n";
        exit 1;
    }
    binmode(STDOUT);
    print STDOUT $image or die "read: cannot send image: $!\n";
    close(STDOUT) or die "read: cannot send image: $!\n";
    exit 5;
}
seek($file, 0, 0) or die "read: cannot rewind $path: $!\n";

while (<$file>) {
    printf "%6d\t%s", $., $_ if $. >= $start;
    exit if $end && $. >= $end;
}
if (!$.) {
    # <https://github.com/zai-org/ZCode/blob/328c1a0c0ffaa5a4f65e8fa199af5e4c20706e5f/apps/zcode-cli/packages/core/src/tool/handlers/read-text.ts#L15>
    print "<system-reminder>Warning: the file exists but the contents are empty.</system-reminder>\n";
}
