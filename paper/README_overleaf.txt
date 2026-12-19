Overleaf: upload NNGP_Survey_arXiv_overleaf.zip (New Project > Upload Project). Compiler: pdfLaTeX, main document main.tex.
Files: main.tex (preamble, title), main_body.tex (the paper), bib.tex (bibliography), figs/*.pdf (figures); the numerical checks live in the separate code repository (nngp-survey-code.zip).
Red text = verify manually (see red_items.md). To remove the red, change \newcommand{\vf}[1]{{\color{red}#1}} in main.tex to \newcommand{\vf}[1]{#1} (and fix the author block).
