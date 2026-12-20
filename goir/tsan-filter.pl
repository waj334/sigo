#!/usr/bin/env perl
# Splits the ThreadSanitizer reports in a sigoc log into PREFIX.<n>.txt and
# prints how many it kept (see goir/tsan.sh).
#
# It drops reports on memory private to one pass instance: a heap block
# allocated by pass P (cloning it, or in its runOnOperation) that both
# accesses reach from P::runOnOperation. MLIR hands a pass instance between
# pool threads through atomics TSan cannot see in the uninstrumented MLIR.
#
# Usage: tsan-filter.pl PREFIX LOG
use strict;
use warnings;

my $prefix = shift;
my ($n, $buf, $sec, %part) = (0);

# The pass classes named by the clonePass and runOnOperation frames of a
# report section: every identifier ending in Pass in the frame's class, so
# that a templated pass counts as both its template and the concrete pass
# among its arguments. ValueNormalizationPass<FuncOp,
# impl::ValueNormalizationFuncPassBase<ValueNormalizationFuncPass> > names
# ValueNormalizationFuncPass, which its clonePass frame (in the base,
# impl::ValueNormalizationFuncPassBase<ValueNormalizationFuncPass>) names too.
sub passes
{
	my %s;
	for my $frame ($_[0] =~ /^\s*#\d+ (.*?)::(?:clonePass|runOnOperation)\(/mg)
	{
		$s{$1} = 1 while $frame =~ /(\w+Pass)\b/g;
	}
	return %s;
}

while (<>)
{
	if (/^WARNING: ThreadSanitizer/)
	{
		($buf, $sec, %part) = ("", "acc1");
	}
	next unless defined $buf;
	$buf .= $_;
	if (/^  Previous/) { $sec = "acc2" }
	elsif (/^  Location is heap block/) { $sec = "loc" }
	elsif (/^  (Thread|Mutex|Location)/) { $sec = "other" }
	$part{$sec} .= $_;
	next unless /^SUMMARY: ThreadSanitizer/;

	my %loc = passes($part{loc} // "");
	my %a1  = passes($part{acc1} // "");
	my %a2  = passes($part{acc2} // "");
	my $private = grep { $a1{$_} && $a2{$_} } keys %loc;
	if (!$private)
	{
		$n++;
		open(my $f, ">", "$prefix.$n.txt") or die "$prefix.$n.txt: $!";
		print $f $buf;
		close $f;
	}
	undef $buf;
}
print "$n\n";
