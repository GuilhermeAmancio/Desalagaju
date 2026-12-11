import pdfplumber

for pdf_file in ['data/raw/mare/tabua_mares_2025.pdf', 'data/raw/mare/tabua_mares_2026.pdf']:
    print(f'\n=== {pdf_file} ===')
    with pdfplumber.open(pdf_file) as pdf:
        print(f'Número de páginas: {len(pdf.pages)}')
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                print(f'\nPágina {i+1}:')
                print(text[:800])
            else:
                print(f'\nPágina {i+1}: (sem texto extraível)')