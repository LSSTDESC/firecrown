=========================================
Installation for development of Firecrown
=========================================

.. role:: bash(code)
   :language: bash

.. note::

   Earlier versions of these instructions did not work for Macs with Apple Silicon processors.
   The current instructions support all platform; the special instructions are no longer needed.

To do development work on Firecrown you need both the Firecrown source code and all the packages upon which Firecrown depends or is used with.
To get the Firecrown source code you will need to clone the Firecrown repository.
Most (but not all) of the dependencies of Firecrown are available through `conda`.
We use `pip` to install only those dependencies not available through `conda`.
The CosmoSIS Standard Library can be delivered only in source form, and must be built into your conda environment

These instructions include details on how to obtain the samplers used with Firecrown.
This is important because if you are doing development it is necessary to make sure what you change or add works with both of the supported samplers.

You only need to clone the Firecrown repository once, and to create the conda environment once.
Every time you want to do development in a new shell session you will need to activate the conda environment and set the environment variables.
You may need to update your conda environment periodically, to keep up with current releases of the packages on which Firecrown depends.
Instructions for doing so are found below.

The continuous integration (CI) testing system used for Firecrown will run tests, execute examples, and employ a variety of code quality verification tools on every pull request.
Failure by any one of these will cause the CI system to automatically reject the pull request.
In order to make it easier to get your pull request passed, these instructions include all the necessary software in the conda environment used for development.
Please see the end of this page for a listing of what the CI system will run, and how to run the same tests yourself.
The CI test jobs install their dependencies from the lockfiles in ``.github/conda-lock``.

Clone the Firecrown repository
==============================

Choose a directory in which to work.
In this directory, you will be cloning the Firecrown repository and later building some of the non-Firecrown code that is not installable through conda.
Note that this is *not* the directory in which the conda environment is created, nor is it the directory in which the CosmoSIS Standard Library (CSL) will be built.

.. code:: bash

    git clone https://github.com/LSSTDESC/firecrown.git    

Installation of dependencies
============================

These instructions will create a new conda environment containing all the packages used in development.
This includes testing and code verification tools used during the development process.
You can create it from ``environment.yml`` or from a lockfile.
A lockfile gives you the same package versions as the CI test jobs, but needs ``conda-lock``, supports only ``linux-64`` and ``osx-arm64``, and lacks new releases until the lockfiles are regenerated.
``environment.yml`` needs only ``conda`` and installs the newest compatible releases, which can differ from what CI tests and can occasionally fail to solve or build.

Using ``environment.yml``
-------------------------

We use the command `conda` in these instructions, but you may prefer instead to use `mamba`.
The Mamba version of Conda is typically faster when *solving* environments, which is done both on installation and during updates of the environment.

We recommend that you execute these commands starting in the same directory as you were in when you cloned the Firecrown repository above.
The `cosmosis-build-standard-library` command below will clone and then build the CosmoSIS Standard Library.
We recommend doing this in the directory in which the conda environment resides.
We have found this helps to make sure that only one version of the CSL is associated with any development efforts using the associated installation of CosmoSIS.
It also makes it easier to keep all of the products in the conda environment consistent when updating is needed.

.. code:: bash

    # conda env update, when run as suggested, is able to create a new environment, as
    # well as updating an existing environment.
    conda env create --name firecrown_developer --file firecrown/environment.yml
    conda activate firecrown_developer
    # CSL_DIR is defined whenever you activate the conda environment.
    # CosmoSIS configuration files use it to find the CSL.
    conda env config vars set CSL_DIR=${CONDA_PREFIX}/cosmosis-standard-library
    # The variable is defined from the next activation of the environment on.
    # So we have to deactivate and then reactivate...
    conda deactivate
    conda activate firecrown_developer
    # Now we can finish building the CosmoSIS Standard Library.
    source ${CONDA_PREFIX}/bin/cosmosis-configure
    # We want to put the CSL into the same directory as conda environment upon which it depends
    pushd ${CONDA_PREFIX}
    cosmosis-build-standard-library
    popd
    # Now change directory into the firecrown repository
    cd firecrown
    # And finally make an editable (developer) installation of firecrown into the conda environment
    python -m pip install --no-deps --editable ${PWD}

Building ``isitgr`` on macOS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On macOS, replace the ``conda env create`` command above with:

.. code:: bash

    MAKEFLAGS=SFFLAGS=-dynamiclib PIP_NO_CACHE_DIR=1 \
        conda env create --name firecrown_developer --file firecrown/environment.yml

``isitgr`` is built from source, and by default links ``libgomp`` statically, which conda-forge's gfortran 15 and newer do not provide.
The failed build is not reported: a Linux library shipped with the ``isitgr`` sources is installed instead, and importing ``pyccl`` then fails with ``slice is not valid mach-o file``.
``MAKEFLAGS`` makes the build link dynamically, and ``PIP_NO_CACHE_DIR`` stops ``pip`` from reusing a broken package that it cached earlier.

To repair an existing environment, activate it and run:

.. code:: bash

    python -m pip cache remove isitgr
    MAKEFLAGS=SFFLAGS=-dynamiclib python -m pip install --no-cache-dir --force-reinstall --no-deps isitgr

Using a lockfile
----------------

This needs ``conda``, ``conda-lock``, and ``git`` on your ``PATH``; CI uses ``conda-lock`` 4.0.5.
From the directory in which you cloned the Firecrown repository, run:

.. code:: bash

    cd firecrown
    ./tools/create-worktree-environment
    conda activate ./.conda-env

The script works in an ordinary clone as well as in a worktree.
It installs the Python 3.14 lockfile into ``.conda-env`` inside the repository, sets ``CSL_DIR``, builds the CosmoSIS Standard Library, and installs Firecrown in editable mode.
On macOS it also applies the ``isitgr`` build settings.
If ``isitgr`` cannot be imported after installation, the script stops; run it again to rebuild the environment.

Worktrunk worktrees
===================

`Worktrunk <https://worktrunk.dev>`__ is a command-line tool for managing Git worktrees.
It provides a convenient interface for creating, switching between, and removing worktrees, making it easier to work on multiple branches or tasks in parallel without repeatedly changing the state of a single working directory.
In Firecrown, using Worktrunk is optional; the workflow described below can also be carried out using standard Git commands.

New worktrees created with ``wt switch`` run ``tools/create-worktree-environment`` as a blocking pre-start hook, so they use the lockfile of their branch, as described above.

The hook does not run for a worktree created with ``git worktree add``.
In that case, run ``./tools/create-worktree-environment`` from the root of the new worktree.

To use the worktree environment without activating it, run commands with ``conda run --prefix .conda-env COMMAND``.
Alternatively, activate it using ``conda activate ./.conda-env`` from the worktree root.
The setup script can also be rerun from another directory after an interrupted setup or a lockfile change.
Worktrunk does not rerun ``pre-start`` when switching to an existing worktree.
To repair an existing worktree, update its checkout to include the revised hook and run ``./tools/create-worktree-environment`` there explicitly.

Checking dependency declarations and lock compatibility
=======================================================

Run ``conda run --prefix .conda-env make deps-check`` to check generated dependency declarations, direct lock compatibility, and validated-constraint reproducibility without writing files or solving an environment.
The checker requires ``packaging`` and access to conda's Python library; ``conda run`` supplies ``CONDA_PYTHON_EXE`` when conda is installed outside the developer environment.
It covers Python 3.12, 3.13, and 3.14 on ``linux-64`` and ``osx-arm64``, requiring each lock's interpreter to match its supported Python line.
All routed runtime, workaround, and development requirements apply to each environment.
Conda-enabled entries use their conda identities and conda version semantics; entries with ``conda: false`` use their pip identities and PEP 440 semantics.
Pip distribution names are normalized, and committed prereleases are eligible when their PEP 440 bounds permit them.
Requirements disabled for both managers have no locked selection to check.

Missing environments, missing direct packages, or incompatible versions fail with the affected environment and requirement.
Validated constraints must match regeneration from the committed conda selections. Compatible older selections pass even when historical lock input hashes or the validated-pin environment digest differ; neither newest versions nor a fresh solve are required. A derived range does not assert that every version within it was runtime-tested.
This establishes direct lock compatibility, not environment rebuildability or Firecrown runtime compatibility.
Conda-lock remains responsible for transitive solving, and runtime tests remain separate.

Pull request CI runs this consistency check for every PR, independent of
canary routing. The production routing decision examines the PR diff and
conservatively includes dependency declarations, Python/project requirements,
locks, generators, build/check entry points, and GitHub configuration. An
irrelevant change produces an explained skip; a routing error fails visibly.
A consistency failure remains mandatory, and the canary admission report
explains why the fresh rebuild did not run. The rebuild is advisory: authors
investigate failures, and reviewers accept unresolved canary risk before merge.
The workflow does not establish that the repository's GitHub required-check
settings include the consistency gate; those settings are managed separately.

Setting your environment for development
========================================

Each time you want to do development in a new shell session you need to activate the conda environment.

Then change into your clone of the Firecrown repository:

.. code:: bash

    conda activate firecrown_developer
    cd /path/to/firecrown

If you installed from a lockfile, use instead:

.. code:: bash

    cd /path/to/firecrown
    conda activate ./.conda-env

The tests can be run with :bash:`pytest`:

.. code:: bash

    python -m pytest -vv

The examples are generated by the :bash:`firecrown examples` command; run it without arguments to list them.
The tests that generate every example and run it with each supported framework are marked ``example`` and can be run with :bash:`make test-example`.

Before committing code
======================

We are using several tools to help improve the quality of the Firecrown code.
Before committing any code, please use the following tools, and address any complaints they raise.
All of these are used as part of the CI system as part of the checking of all pull requests.

.. code:: bash

    # We are using black to keep consistent formatting across all python source files.
    black firecrown tests

    # We are using flake8 to help verify PEP8 compliance.
    flake8 firecrown tests

    # We are using pylint to enforce a variety of rules.
    # Different directories require some different rules.
    pylint firecrown
    pylint --rcfile tests/pylintrc tests

    # We are using type hints and mypy to help catch type-related errors.
    mypy -p firecrown -p tests

Keeping your conda environment up-to-date
=========================================

Many of the packages in the ecosystem upon which Firecrown depends are under continuous development.
In order to keep up with these developments it is necessary to periodically update your conda environment.
How often you do so is a matter of personal taste.
If you find that you have run all the required tests and tools (described above) successfully in your development build, but the CI system rejects a PR because of failures, the issue may be a difference between your dependencies and those in the lockfiles.

If you installed from a lockfile, run ``./tools/create-worktree-environment`` again after pulling changes, with the environment deactivated.
It reinstalls the packages only if the lockfile has changed.

The rest of this section applies to an environment created from ``environment.yml``.
Because not all of the products upon which Firecrown depends are installed with `conda` the instructions to update your environment have several steps.
The order of these steps is important.
If you get any errors regarding missing packages from the `pip` step, please try installing those packages with `conda` and then repeat the `pip` step.
Please also file an issue in the GitHub issue tracker describing the failure.

.. code:: bash

    
    # Update the packages installed with conda
    # Make sure you have the firecrown_developer environment active.
    conda update --all
    
    # Update the pip-installed products.
    # The --no-deps flag is critical to avoid accidentally installing new packages
    # with pip (rather than with conda).
    python -m pip install --upgrade --no-deps autoclasstoc cobaya pygobject-stubs
    # Rebuild the CSL
    pushd ${CSL_DIR}
    # Optionally, you may want to update to the newest version of the CSL
    # To do so, use the following:
    #      git pull
    source ${CONDA_PREFIX}/bin/cosmosis-configure
    make
    # Move back to the firecrown repository
    popd
