"""Build both PDFs using the pinned Typst Python binding."""
import typst

for source, filename in [('paper.typ', 'Reset-evidence.pdf'),
                         ('guide.typ', 'Understanding-undo-maps.pdf')]:
    try:
        typst.compile(source, output=filename, timestamp=1797724800)
    except typst.TypstError as error:
        print(error.diagnostic)
        raise
