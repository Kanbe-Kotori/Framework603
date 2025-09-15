import openpyxl


def export_bibitems(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active

    for row in ws.iter_rows(min_row=2, values_only=True):
        paper_name, journal_name, doi, dataset_type, paradigm, ref_no, citation, content = row

        print(f"\\bibitem{{{ref_no}}} {citation}")
        print(f"\\href{{https://doi.org/{doi}}}{{{doi}}}")
        print()


if __name__ == "__main__":
    export_bibitems("papers_info.xlsx")
