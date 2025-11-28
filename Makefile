.ONESHELL:

CONDAPATH = $$(conda info --base)

# set default value
enable ?= all_extra
install:
	conda env create -f environment.yml
	SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True ${CONDAPATH}/envs/flamby/bin/pip install -e .[${enable}]

install-mac:
	conda env create -f environment.yml
	conda install nomkl
	SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True ${CONDAPATH}/envs/flamby/bin/pip install -e .[${enable}]

update:
	conda env update --prune -f environment.yml
	SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True ${CONDAPATH}/envs/flamby/bin/pip install -U .[${enable}]

clean:
	conda env remove --name flamby
