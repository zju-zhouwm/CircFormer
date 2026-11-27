from collections import Counter
from itertools import groupby
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from config import FLANK_BP

BP_COLUMNS = ['chrom', 'left_bp', 'right_bp', 'read', 'tier', 'n_support']
STATS_COLUMNS = ['chrom', 'start', 'end', 'n_split', 'n_split_pairs', 'n_discordant_pairs']


def sort_bam(input_bam, output_bam):
    try:
        import pysam
    except ImportError as error:
        raise RuntimeError('Install pysam to run BAM candidate extraction') from error
    try:
        pysam.sort('-n', '-o', str(output_bam), str(input_bam))
    except pysam.SamtoolsError as error:
        raise RuntimeError(f'BAM name sort failed: {error}') from error


def _is_r2f1_discordant(mate1, mate2):
    if mate1.reference_name != mate2.reference_name or mate1.is_reverse == mate2.is_reverse:
        return False
    reverse, forward = (mate1, mate2) if mate1.is_reverse else (mate2, mate1)
    return reverse.reference_start < forward.reference_start


def _parse_cigar(cigar):
    pieces = [(int(length), operation) for length, operation in re.findall(r'(\d+)([MIDNSHP=X])', cigar or '')]
    if not pieces or ''.join(f'{length}{operation}' for length, operation in pieces) != cigar or any(length < 1 for length, _ in pieces):
        raise ValueError(f'Invalid CIGAR: {cigar}')
    return pieces


def _segment(start, cigar):
    pieces = _parse_cigar(cigar)
    if start < 0 or any(operation == 'N' for _, operation in pieces):
        raise ValueError('Negative coordinates and spliced CIGARs are unsupported split evidence')
    leading = trailing = 0
    first, last = 0, len(pieces)
    while first < last and pieces[first][1] in 'SH':
        leading += pieces[first][0]
        first += 1
    while last > first and pieces[last - 1][1] in 'SH':
        last -= 1
        trailing += pieces[last][0]
    if any(operation in 'SH' for _, operation in pieces[first:last]):
        raise ValueError('Internal clipping is unsupported')
    total = sum(length for length, operation in pieces if operation in 'MISH=X')
    span = sum(length for length, operation in pieces if operation in 'MD=X')
    if span < 1 or total - leading - trailing < 1:
        raise ValueError('Alignment must consume both reference and query bases')
    return {'start': start, 'end': start + span, 'q_start': leading,
            'q_end': total - trailing, 'q_total': total, 'clip': max(leading, trailing)}


def _parse_sa_tag(read, diagnostics=None):
    if not read.has_tag('SA'):
        return []
    parsed = []
    for entry in read.get_tag('SA').strip(';').split(';'):
        try:
            fields = entry.split(',')
            if len(fields) != 6 or fields[2] not in ('+', '-'):
                raise ValueError('Malformed SA entry')
            start, mapq, nm = int(fields[1]) - 1, int(fields[4]), int(fields[5])
            if not 0 <= mapq <= 255 or nm < 0:
                raise ValueError('Invalid SA quality/edit distance')
            segment = _segment(start, fields[3])
            parsed.append({**segment, 'chrom': fields[0], 'strand': fields[2],
                           'mapq': mapq})
        except (ValueError, TypeError):
            if diagnostics is not None:
                diagnostics['malformed_or_unsupported_sa'] += 1
    return parsed


def _extract_split_positions(read, primary, supplementary):
    strand = '-' if read.is_reverse else '+'
    if supplementary['chrom'] != read.reference_name or supplementary['strand'] != strand:
        raise ValueError('Split segments must share chromosome and strand')
    if primary['q_total'] != supplementary['q_total']:
        raise ValueError('Split CIGARs disagree on full query length')
    first, second = sorted((primary, supplementary), key=lambda segment: segment['q_start'])
    gap = second['q_start'] - first['q_end']
    if abs(gap) > 10 or first['q_start'] == second['q_start']:
        raise ValueError('Query segments do not meet at one junction (tolerance 10 bp)')
    if first['start'] <= second['start']:
        raise ValueError('Query segments do not cross a backward reference junction')
    # CIGARs on the same strand share reference-oriented query coordinates,
    # including reverse-strand reads. The high-coordinate segment precedes
    # the low-coordinate segment around the circle junction.
    left, right = second['start'], first['end']
    if left >= right:
        raise ValueError('Invalid junction interval')
    return left, right


def _split_candidates(read, min_mapq, min_clip_len, diagnostics):
    if not read.has_tag('SA'):
        return []
    try:
        primary = _segment(read.reference_start, read.cigarstring)
    except (ValueError, TypeError):
        diagnostics['invalid_primary_cigar'] += 1
        return []
    if primary['clip'] < min_clip_len:
        diagnostics['short_or_missing_clip'] += 1
        return []
    entries = _parse_sa_tag(read, diagnostics)
    candidates = []
    for sa in entries:
        if sa['mapq'] < min_mapq:
            diagnostics['low_sa_mapq'] += 1
            continue
        try:
            left, right = _extract_split_positions(read, primary, sa)
        except ValueError:
            diagnostics['incompatible_split_geometry'] += 1
            continue
        candidates.append((left, right, sa))
    return sorted(candidates, key=lambda item: (-item[2]['mapq'], item[0], item[1]))


def _pair_evidence(read1, read2, min_mapq=20, min_clip_len=5, max_mate_distance=50, diagnostics=None):
    diagnostics = diagnostics if diagnostics is not None else Counter()
    if min(read1.mapping_quality, read2.mapping_quality) < min_mapq:
        diagnostics['low_primary_mapq_pair'] += 1
        return None
    if read1.reference_name != read2.reference_name:
        diagnostics['cross_chromosome_pair'] += 1
        return None
    c1 = _split_candidates(read1, min_mapq, min_clip_len, diagnostics)
    c2 = _split_candidates(read2, min_mapq, min_clip_len, diagnostics)
    matches = [(a, b) for a in c1 for b in c2
               if abs(a[0] - b[0]) <= max_mate_distance and abs(a[1] - b[1]) <= max_mate_distance]
    if matches:
        a, b = min(matches, key=lambda pair: (-(pair[0][2]['mapq'] + pair[1][2]['mapq']),
                                              abs(pair[0][0] - pair[1][0]) + abs(pair[0][1] - pair[1][1])))
        return {'tier': 'A', 'left': (a[0] + b[0]) // 2, 'right': (a[1] + b[1]) // 2,
                'support': 2}
    for normal, candidates in ((read2, c1), (read1, c2)):
        if normal.has_tag('SA'):
            continue
        for left, right, _ in candidates:
            if (normal.reference_end is not None and normal.reference_start >= left - max_mate_distance
                    and normal.reference_end <= right + max_mate_distance
                    and normal.reference_start < normal.reference_end):
                return {'tier': 'B', 'left': left, 'right': right, 'support': 1}
    if _is_r2f1_discordant(read1, read2):
        return {'tier': 'discordant'}
    return None


def extract_candidate_reads(input_bam, disc_bed, split_bp_bed,
                            min_mapq=20, min_clip_len=5, max_mate_distance=50, logger=None):
    import pysam
    logger = logger or logging.getLogger('eccdna.pipeline')
    if min_mapq < 0 or min_clip_len < 1 or max_mate_distance < 0:
        raise ValueError('Invalid read-filter settings')
    diagnostics = Counter()
    with pysam.AlignmentFile(str(input_bam), 'rb') as bam, \
            open(disc_bed, 'w', encoding='utf-8') as disc_file, \
            open(split_bp_bed, 'w', encoding='utf-8') as bp_file:
        # samtools sort -n makes each query-name group contiguous. No whole-BAM mate buffer.
        for name, alignments in groupby(bam.fetch(until_eof=True), key=lambda read: read.query_name):
            reads = []
            for read in alignments:
                diagnostics['alignment_records'] += 1
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    continue
                if not read.is_paired or read.mate_is_unmapped or read.mapping_quality < min_mapq:
                    diagnostics['unpaired_or_low_primary_mapq'] += 1
                    continue
                reads.append(read)
            r1, r2 = [r for r in reads if r.is_read1], [r for r in reads if r.is_read2]
            if len(r1) != 1 or len(r2) != 1:
                diagnostics['unmatched_or_ambiguous_pair'] += 1
                continue
            evidence = _pair_evidence(r1[0], r2[0], min_mapq, min_clip_len, max_mate_distance, diagnostics)
            if evidence is None:
                continue
            tier = evidence['tier']
            diagnostics[f'tier_{tier}_pairs'] += 1
            if tier == 'discordant':
                for read in (r1[0], r2[0]):
                    if read.reference_end is not None and read.reference_start < read.reference_end:
                        disc_file.write(f'{read.reference_name}\t{read.reference_start}\t{read.reference_end}\t{name}\t{"-" if read.is_reverse else "+"}\n')
                continue
            bp_file.write(f'{r1[0].reference_name}\t{evidence["left"]}\t{evidence["right"]}\t{name}\t{tier}\t{evidence["support"]}\n')
    logger.info('Read extraction diagnostics: %s', dict(diagnostics))
    return dict(diagnostics)


def _merge_support(target, source):
    for read, count in source.items():
        target[read] = max(target.get(read, 0), count)


def cluster_breakpoints(split_bp_bed, disc_bed, output_bed, eps=200, min_samples=1,
                        min_length=50, max_length=10000):
    """Cluster precise endpoints; never infer missing breakpoints from alignment intervals."""
    if eps <= 0 or min_samples < 1 or min_length < 1 or max_length < min_length:
        raise ValueError('Invalid clustering or length settings')
    bp = (pd.read_csv(split_bp_bed, sep='\t', header=None, names=BP_COLUMNS,
                      dtype={'chrom': str, 'read': str, 'tier': str}, keep_default_na=False)
          if Path(split_bp_bed).stat().st_size else pd.DataFrame(columns=BP_COLUMNS))
    candidates = []
    if not bp.empty:
        bp = bp[(bp.left_bp >= 0) & (bp.right_bp - bp.left_bp).between(min_length, max_length)]
        if not bp.n_support.isin([1, 2]).all():
            raise ValueError('Split support must be one or two reads per pair')
    for chrom, group in bp.groupby('chrom'):
        group = group.reset_index(drop=True)
        # Use the same algorithm and units even with a single candidate.
        left_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(group[['left_bp']])
        right_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(group[['right_bp']])
        group = group.assign(left_cluster=left_labels, right_cluster=right_labels)
        valid = group[(left_labels >= 0) & (right_labels >= 0)]
        for _, paired in valid.groupby(['left_cluster', 'right_cluster']):
            # Both endpoints must come from this pair of clusters.
            start, end = int(paired.left_bp.median()), int(paired.right_bp.median())
            votes = paired.groupby('read').n_support.max().to_dict()
            candidates.append({'chrom': chrom, 'start': start, 'end': end, 'support': votes})
    merged = []
    for candidate in sorted(candidates, key=lambda item: (item['chrom'], item['start'], item['end'])):
        previous = merged[-1] if merged else None
        if (previous and candidate['chrom'] == previous['chrom']
                and (abs(candidate['start'] - previous['start']) <= eps or abs(candidate['end'] - previous['end']) <= eps)
                and candidate['start'] <= previous['end'] + eps
                and max(previous['end'], candidate['end']) - previous['start'] <= max_length):
            previous['start'] = min(previous['start'], candidate['start'])
            previous['end'] = max(previous['end'], candidate['end'])
            _merge_support(previous['support'], candidate['support'])
        else:
            merged.append(candidate)
    discordant = [set() for _ in merged]
    if merged and Path(disc_bed).stat().st_size:
        if shutil.which('bedtools') is None:
            raise RuntimeError('Discordant-pair overlap counting requires bedtools in PATH')
        with TemporaryDirectory(prefix='circformer_overlap_') as temporary:
            intervals, overlaps = Path(temporary) / 'candidates.bed', Path(temporary) / 'overlaps.tsv'
            with intervals.open('w', encoding='utf-8') as handle:
                for index, candidate in enumerate(merged):
                    handle.write(f'{candidate["chrom"]}\t{candidate["start"]}\t{candidate["end"]}\t{index}\n')
            with overlaps.open('w', encoding='utf-8') as handle:
                command = ['bedtools', 'intersect', '-a', str(intervals), '-b', str(disc_bed), '-wa', '-wb']
                result = subprocess.run(command, stdout=handle, stderr=subprocess.PIPE, text=True)
                if result.returncode:
                    raise RuntimeError(f'bedtools intersect failed: {result.stderr.strip()}')
            with overlaps.open(encoding='utf-8') as handle:
                for line in handle:
                    values = line.rstrip().split('\t')
                    discordant[int(values[3])].add(values[7])  # B column four is the query-name/pair ID.
    rows = [{'chrom': candidate['chrom'], 'start': candidate['start'], 'end': candidate['end'],
             'n_split': sum(candidate['support'].values()), 'n_split_pairs': len(candidate['support']),
             'n_discordant_pairs': len(discordant[index])} for index, candidate in enumerate(merged)]
    result = pd.DataFrame(rows, columns=STATS_COLUMNS)
    result.to_csv(output_bed, sep='\t', header=False, index=False)
    return result


def write_candidate_outputs(frame, bed_file, table_file=None):
    """BED6 stores ID/score/strand; named statistics live in the accompanying TSV."""
    table_file = table_file or str(Path(bed_file).with_suffix('.tsv'))
    frame.to_csv(table_file, sep='\t', index=False)
    with open(bed_file, 'w', encoding='utf-8') as handle:
        for row in frame.itertuples():
            handle.write(f'{row.chrom}\t{row.start}\t{row.end}\t{row.candidate_id}\t0\t.\n')


def filter_candidates(clustered_bed, output_bed, min_split_reads=1, min_length=50, max_length=10000, output_tsv=None):
    if min_split_reads < 1 or min_length < 1 or max_length < min_length:
        raise ValueError('Invalid candidate filtering settings')
    frame = (pd.read_csv(clustered_bed, sep='\t', header=None, names=STATS_COLUMNS,
                         dtype={'chrom': str}, keep_default_na=False)
             if Path(clustered_bed).stat().st_size else pd.DataFrame(columns=STATS_COLUMNS))
    frame['length'] = frame['end'] - frame['start']
    frame = frame[(frame.n_split >= min_split_reads) & frame.length.between(min_length, max_length)].copy()
    frame = frame.sort_values(['chrom', 'start', 'end']).reset_index(drop=True)
    frame['candidate_id'] = [f'{row.chrom}:{int(row.start)}-{int(row.end)}' for row in frame.itertuples()]
    frame = frame[['candidate_id', *STATS_COLUMNS, 'length']]
    write_candidate_outputs(frame, output_bed, output_tsv)
    return frame


def extract_sequences(reference, candidates, fasta, flank_csv=None):
    from Bio import SeqIO

    groups = {chrom: list(rows.itertuples(index=False))
              for chrom, rows in candidates.groupby('chrom', sort=False)}
    triplets = []
    with Path(reference).open(encoding='utf-8') as handle, fasta.open('w', encoding='utf-8') as output:
        if groups:
            for record in SeqIO.parse(handle, 'fasta'):
                sequence = record.seq
                for row in groups.pop(record.id, []):
                    start, end = row.start, row.end
                    if not 0 <= start < end <= len(sequence):
                        raise ValueError(f'Invalid reference interval {row.candidate_id}')
                    main = str(sequence[start:end]).upper()
                    output.write(f'>{row.candidate_id}\n{main}\n')
                    if flank_csv is not None:
                        up = str(sequence[max(0, start - FLANK_BP):start]).upper().rjust(FLANK_BP, 'N')
                        down = str(sequence[end:end + FLANK_BP]).upper().ljust(FLANK_BP, 'N')
                        triplets.append((row.candidate_id, main, up, down))
                if not groups:
                    break
    if groups:
        raise ValueError(f'Reference FASTA lacks candidate chromosomes: {", ".join(groups)}')
    if flank_csv is not None:
        frame = pd.DataFrame(triplets, columns=['candidate_id', 'main', 'up', 'down'])
        frame.set_index('candidate_id').reindex(candidates.candidate_id).reset_index().to_csv(flank_csv, index=False)


def run_candidates(input_bam, reference, output, cluster_eps=200, model_path=None, batch_size=4,
                   device=None, num_workers=0, threshold=0.5):
    output = Path(output)
    names = ['candidates.bed', 'candidates.tsv', 'candidates.fa', 'run_metadata.json']
    if model_path is not None:
        from checkpoint import checkpoint_path, load_model
        from predictor import predict_probabilities, prediction_frame
        from preprocess import TripletDataset, make_loader

        names += ['candidate_sequences.csv', 'predictions.csv']
        checkpoint = checkpoint_path(model_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    protected = {Path(input_bam).resolve(), Path(reference).resolve()}
    if model_path is not None:
        protected.add(checkpoint.resolve())
    if protected.intersection((output / name).resolve() for name in names):
        raise ValueError('Candidate outputs must differ from the inputs')

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='circformer_', dir=output) as temporary:
        work = Path(temporary)
        sorted_bam = work / 'sorted.bam'
        discordant, breakpoints = work / 'discordant.bed', work / 'breakpoints.bed'
        clustered = work / 'clustered.tsv'
        sort_bam(input_bam, sorted_bam)
        diagnostics = extract_candidate_reads(sorted_bam, discordant, breakpoints)
        cluster_breakpoints(breakpoints, discordant, clustered, eps=cluster_eps)
        candidates = filter_candidates(clustered, work / 'candidates.bed', output_tsv=work / 'candidates.tsv')
        sequences = work / 'candidate_sequences.csv' if model_path is not None else None
        extract_sequences(reference, candidates, work / 'candidates.fa', sequences)

        if model_path is not None:
            model, target = load_model(checkpoint, device)
            probabilities = np.empty((0, 2))
            if not candidates.empty:
                dataset = TripletDataset(sequences, require_labels=False)
                loader = make_loader(dataset, batch_size, num_workers, target)
                probabilities, _ = predict_probabilities(model, loader, target)
            frame = prediction_frame(probabilities, threshold).drop(columns='row_index')
            frame.insert(0, 'candidate_id', candidates.candidate_id)
            frame.to_csv(work / 'predictions.csv', index=False)

        metadata = {'input_bam': str(Path(input_bam).resolve()), 'reference': str(Path(reference).resolve()),
                    'cluster_eps': cluster_eps, 'read_diagnostics': diagnostics,
                    'candidate_count': len(candidates)}
        (work / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        for name in names:
            (work / name).replace(output / name)
    return len(candidates)
