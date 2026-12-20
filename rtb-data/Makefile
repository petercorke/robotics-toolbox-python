.FORCE:

BLUE=\033[0;34m
BLACK=\033[0;30m
PYTHON ?= python

help:
	@echo " make dist - build source and wheel distributions"
	@echo " make wheel - build wheel distribution"
	@echo " make clean - remove build artifacts"
	@echo " make help - this message$(BLACK)"
	@echo ""
	@echo "To release, change version in pyproject.toml, merge, then push a tag rtb-data-vX.Y.Z:"
	@echo "the Release rtb-data workflow builds and publishes it to PyPI."


dist: .FORCE
	$(PYTHON) -m build

wheel: .FORCE
	$(PYTHON) -m build --wheel

clean: .FORCE
	-rm -rf build
	-rm -r *.egg-info
	-rm -rf dist
	-rm -rf .pytest_cache
	-rm -rf .hatch

