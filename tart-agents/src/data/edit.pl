# Validate and replace literal text while holding an exclusive file lock.
use strict;
use warnings;
use IO::Handle ();
use utf8 ();
use Errno qw(ENOENT);
use Fcntl qw(O_RDWR O_NONBLOCK LOCK_EX);

# Status 3 means missing, 4 means non-regular, 5/6 are match failures,
# and 7 reports a file that cannot be read as UTF-8.
my $path = $ARGV[0] // '';
my ($old, $new, $all) = @ENV{qw(TART_OLD TART_NEW TART_ALL)};
if (!length $path) { warn "edit: no file given\n"; exit 1 }
if (!defined $old || !length $old) { warn "edit: old_string is empty\n"; exit 1 }
if (!defined $new) { warn "edit: new_string is unset\n"; exit 1 }
$all //= '';
sub reject_special { print STDERR "edit: not a regular file: $path"; exit 4 }
reject_special() if stat($path) && !-f _;
my $file;
if (!sysopen($file, $path, O_RDWR | O_NONBLOCK)) {
    exit 3 if $! == ENOENT;
    my $error = "$!";
    warn "edit: cannot open $path: $error\n";
    exit 1;
}
-f $file or reject_special();
binmode($file);
flock($file, LOCK_EX) or do {
    warn "edit: cannot lock $path: $!\n";
    exit 1;
};

$! = 0;
my $original = do { local $/; <$file> };
my $error = "$!" if $!;
$original //= '';
my $decoded = $original;
# Perl's decoder permits code points outside Unicode scalar values.
if ($error || !utf8::decode($decoded) || $decoded =~ /[\x{D800}-\x{DFFF}]|[^\x{0}-\x{10FFFF}]/) {
    print STDERR "edit: cannot read $path: ", ($error // 'stream did not contain valid UTF-8');
    exit 7;
}
my $updated = $original;
my $count = ($updated =~ s/\Q$old\E/$new/g);
exit 5 unless $count;
if ($count > 1 && $all ne '1') { print $count; exit 6 }

seek($file, 0, 0) or do { warn "edit: cannot seek $path: $!\n"; exit 1 };
truncate($file, 0) or do { warn "edit: cannot truncate $path: $!\n"; exit 1 };
$file->autoflush(1);
unless (print {$file} $updated) {
    my $write_error = $!;
    seek($file, 0, 0);
    truncate($file, 0);
    print {$file} $original;
    warn "edit: cannot write $path: $write_error (restore attempted)\n";
    exit 1;
}
close($file) or do { warn "edit: cannot close $path: $! (file may be damaged)\n"; exit 1 };
