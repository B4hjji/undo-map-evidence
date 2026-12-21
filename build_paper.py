"""Build the research paper using the pinned Typst Python binding."""
import typst

try:
    typst.compile('paper.typ', output='Reset-evidence.pdf', timestamp=1797724800)
except typst.TypstError as error:
    print(error.diagnostic)
    raise
