# make          draft PDFs (open points in red)
# make arxiv    resdcs-arxiv.tar.gz: self-contained source for arXiv, with
#               the open points hidden; check the PDF in arxiv/ before upload
# make clean

.PHONY: all arxiv overleaf clean

all:
	latexmk -pdf -interaction=nonstopmode resdcs.tex
	latexmk -pdf -interaction=nonstopmode resdcs_dcc.tex

arxiv:
	rm -rf arxiv && mkdir -p arxiv/figures
	printf '\\def\\final{}\n' > arxiv/resdcs.tex
	cat resdcs.tex >> arxiv/resdcs.tex
	cp refs.bib arxiv/
	cp figures/*.tex figures/frozen_memory.png arxiv/figures/
	cp ../docs/block_grid_16_films.png arxiv/figures/
	cd arxiv && latexmk -pdf -interaction=nonstopmode resdcs.tex
	cd arxiv && tar czf ../resdcs-arxiv.tar.gz resdcs.tex resdcs.bbl figures
	@echo "wrote resdcs-arxiv.tar.gz; proof: arxiv/resdcs.pdf"

clean:
	latexmk -C resdcs.tex; latexmk -C resdcs_dcc.tex; rm -rf arxiv resdcs-arxiv.tar.gz

# make overleaf  resdcs-overleaf.zip: the draft (open points shown) with
#                bibliography and figures, to upload as a new Overleaf project
overleaf:
	rm -rf overleaf resdcs-overleaf.zip && mkdir -p overleaf/figures
	cp resdcs.tex refs.bib overleaf/
	cp figures/*.tex figures/frozen_memory.png overleaf/figures/
	cp ../docs/block_grid_16_films.png overleaf/figures/
	cd overleaf && latexmk -pdf -interaction=nonstopmode resdcs.tex >/dev/null
	cd overleaf && zip -q -r ../resdcs-overleaf.zip resdcs.tex refs.bib figures
	rm -rf overleaf
	@echo "wrote resdcs-overleaf.zip"
