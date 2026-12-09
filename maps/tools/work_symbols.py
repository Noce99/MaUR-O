"""Adds the club's work symbols (Ori to-do #14) to a symbol set of the crate,
in place: `maps/ISSprOM_4k.omap` and `maps/ISOM_10k.omap`.

    python3 maps/tools/work_symbols.py maps/ISSprOM_4k.omap
    python3 maps/tools/work_symbols.py maps/ISOM_10k.omap

A work symbol is not part of the map: it is what the mappers draw for themselves
while they make it. MaUR-O keeps its objects in the world map, but never draws them
(mot_symbols::work); a Mapper file has them hidden (is_hidden), as the set does, so
they are not on the map until the mapper shows them. They are the same in both sets,
at the same size: a check of the paper's minimums, not of the map's.

- 901 Gauge dot: a purple dot 0.4 mm across, the least width of many things on
  the map, set beside a gap to see whether it is wide enough;
- 902 Contour survey line: a thin red line, 0.10 mm, to survey the contours by;
- 903 Gate that can be opened: the crossing point (710.1 in ISSprOM, 710 in ISOM),
  in blue, for the gates the team can open.

They take the codes 901 to 903, which no standard uses, and are at the end of the
set: MaUR-O's ids are the order of the set's symbols, and are never renumbered. Their
names end in WORK_NAME, by which MaUR-O knows them. The red is a colour of its own,
"Red for work symbols", on top of every other: shown in Mapper, a work symbol is
over the whole map.
"""
import re
import sys

from omapedit import Omap, strip_icon

path = sys.argv[1]
o = Omap(open(path, encoding='utf-8').read())
assert not any(code in ('901', '902', '903') for _, _, code in o._top_symbols()), \
    'the set has its work symbols already'

WORK_NAME = ' [WORK: not on the map]'
WORK_DESC = 'A WORK SYMBOL, NOT ON THE MAP: drawn by the mappers for themselves, hidden. '

def desc(text):
    return '<description>' + text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;') + '</description>'

o.insert_color(0, 'name="Red for work symbols" c="0" m="1" y="1" k="0" opacity="1">'
               '<spotcolors><namedcolor>RED</namedcolor></spotcolors><cmyk method="custom"/>'
               '<rgb method="cmyk" r="1" g="0" b="0"/></color>')
RED = o.color_index('Red for work symbols')
issprom = 'Upper purple for course overprint' in o.t
PURPLE = o.color_index('Upper purple for course overprint' if issprom else 'Purple for course overprint')
BLUE = o.color_index('Blue 100% point and line symbols' if issprom else 'Blue 100%')
CROSSING = '710.1' if issprom else '710'

ids = []

def symbol(type_, code, name, body, description):
    ids.append(max([o.next_id()] + [i + 1 for i in ids]))
    return (f'<symbol type="{type_}" id="{ids[-1]}" code="{code}" name="{name}{WORK_NAME}" '
            f'is_hidden="true">{desc(WORK_DESC + description)}{body}</symbol>')

work = [
    symbol(1, '901', 'Gauge dot',
           f'<point_symbol inner_radius="200" inner_color="{PURPLE}" outer_width="0" '
           f'outer_color="-1" elements="0"/>',
           'A purple dot 0.4 mm across, the least width of many things on the map: set '
           'beside a gap, it shows whether the gap is wide enough.'),
    symbol(2, '902', 'Contour survey line',
           f'<line_symbol color="{RED}" line_width="100" minimum_length="0" join_style="1" '
           'cap_style="1" start_offset="0" end_offset="0" segment_length="4000" end_length="0" '
           'show_at_least_one_symbol="true" minimum_mid_symbol_count="0" '
           'minimum_mid_symbol_count_when_closed="0" dash_length="4000" break_length="1000" '
           'dashes_in_group="1" in_group_break_length="500" mid_symbols_per_spot="1" '
           'mid_symbol_distance="0"/>',
           'A thin red line, 0.10 mm, to survey the contours by.'),
]
# 903: the crossing point's drawing, its purple blue.
crossing = strip_icon(o.get(CROSSING))
point = re.search(r'<point_symbol .*</point_symbol>', crossing, re.S).group(0)
own_purple = {int(c) for c in re.findall(r'\bcolor="(\d+)"', point)}
assert len(own_purple) == 1, own_purple
point = re.sub(r'\b(color|inner_color|outer_color)="%d"' % own_purple.pop(),
               lambda m: f'{m.group(1)}="{BLUE}"', point)
work.append(symbol(1, '903', 'Gate that can be opened', point,
                   f'The crossing point ({CROSSING}) in blue: a gate the team can open.'))

last = o._top_symbols()[-1][2]
for s in work:
    code = re.match(r'<symbol [^>]*code="([^"]*)"', s).group(1)
    o.insert_after(last, s)
    last = code
o.renumber()
o.fix_counts()
open(path, 'w', encoding='utf-8').write(o.t)
print('symbols', len(o._top_symbols()))
