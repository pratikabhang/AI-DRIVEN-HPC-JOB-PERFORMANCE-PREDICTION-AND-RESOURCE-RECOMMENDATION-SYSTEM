DOCS = Research_Paper HPC_AI_Advisor_Final_Report Viva_and_Presentation_Prep Six_Week_Milestone_Plan
all: $(addsuffix .pdf,$(DOCS))
%.pdf: %.tex
	xelatex -interaction=nonstopmode -halt-on-error $<
	xelatex -interaction=nonstopmode -halt-on-error $<
clean:
	rm -f *.aux *.log *.out *.toc
