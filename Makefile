# Since cio_lio_map/cio_lio_core/cio_lio_ros' package.xml files live one level
# below src/cio_lio/ (not at its root), colcon's package discovery no longer
# stops at src/cio_lio/ as a single package boundary and will recurse into
# build/ looking for more packages -- including FetchContent's internal
# "*-populate"/"*-subbuild" projects under build/**/_deps/, which it then
# tries (and fails) to build/reconfigure as if they were real packages.
# Mark build/ ignored up front, before any cmake/pip invocation creates it,
# to close that window (see CLAUDE.md's "Known gotchas").
.PHONY: ignore-build-dir
ignore-build-dir:
	mkdir -p build && touch build/COLCON_IGNORE

.PHONY: install
install: ignore-build-dir
	pip install -v ".[all]"

.PHONY: editable
editable: ignore-build-dir
	pip install scikit-build-core pyproject_metadata pathspec pybind11 ninja cmake && pip install --no-build-isolation -ve  ".[all]"

.PHONY: core
core: ignore-build-dir
	cmake -G Ninja -S cio_lio_core -B build/core \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
		-DCMAKE_POSITION_INDEPENDENT_CODE=ON \
		-DCIO_LIO_MAP_FETCH_CONTENT_DEPS=ON \
		-DCIO_LIO_CORE_FETCH_CONTENT_DEPS=ON \
		-DCIO_LIO_MAP_BUILD_AMENT_PACKAGE=OFF \
		-DCIO_LIO_CORE_BUILD_AMENT_PACKAGE=OFF \
		-DCIO_LIO_MAP_BUILD_TESTS=ON \
		-DCIO_LIO_CORE_BUILD_TESTS=ON
	cmake --build build/core

.PHONY: core-test
core-test: core
	ctest --test-dir build/core --output-on-failure

.PHONY: clean
clean:
	rm -rf build


