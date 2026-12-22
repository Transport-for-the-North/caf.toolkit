"""
Helper functions for creating and managing a logger.

This module is designed to initialise Python logging consistently
and automatically log tool and system information.

Classes
-------
LogHelper
    Main context manager class for creating and managing loggers and
    logging key tool / system information.
TemporaryLogFile
    Context manager for adding a log file handler to a logger and
    removing it when done.
"""

from __future__ import annotations

import contextlib
import functools
import getpass
import logging
import os
import pathlib
import platform
import re
import subprocess
import sys
import warnings

# Built-Ins
from collections.abc import Callable, Collection, Hashable, Mapping
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Protocol

# Third Party
import psutil
import pydantic
import pydantic_core
import tqdm.contrib.logging as tqdm_log
from psutil import _common
from pydantic import dataclasses, types

from caf.toolkit import config_base

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from dataclasses import Field
    from types import TracebackType
    from typing import Self

# # # CONSTANTS # # #
DEFAULT_CONSOLE_FORMAT = "[%(asctime)s - %(levelname)-8.8s] %(message)s"
DEFAULT_CONSOLE_DATETIME = "%H:%M:%S"
DEFAULT_FILE_FORMAT = "%(asctime)s [%(name)-40.40s] [%(levelname)-8.8s] %(message)s"
DEFAULT_FILE_DATETIME = "%d-%m-%Y %H:%M:%S"
LOG = logging.getLogger(__name__)
_WARNINGS_LOGGER_NAME = "py.warnings"

# fmt: off
_EXCLUDED_JSON_EXTRA = (
    "msg", "message", "args", "name", "levelname", "levelno",
    "asctime", "created", "msecs", "relativeCreated", "funcName",
    "lineno", "module", "pathname", "filename", "exc_info", "exc_text",
    "stack_info", "process", "processName", "thread","threadName", "taskName",
)
"""Specific keys in `LogRecord.__dict__` to exclude from JSON output."""
# fmt: on

# Get lookup between name of level and integer value
_LEVEL_LOOKUP: dict[str, int]
if sys.version_info.minor <= 10:
    # pylint: disable=protected-access
    _LEVEL_LOOKUP = logging._nameToLevel.copy()
else:
    # getLevelNamesMapping added to logging in v3.11
    _LEVEL_LOOKUP = logging.getLevelNamesMapping()  # pylint: disable=no-member

# # # ENVIRONMENT VARIABLE # # #
_CAF_LOG_LEVEL = os.getenv("CAF_LOG_LEVEL", "INFO")

# Regular expression for semantic versioning string from https://semver.org/
_SEMVER_REGEX = (
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+(?P<buildmetadata>[0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)


# # # CLASSES # # #


class LoggingWarning(Warning):
    """Warnings from :class:`LogHelper` and other toolkit logging functionality."""


def git_describe() -> str | None:
    """Run git describe command and return string if successful."""
    cmd = ["git", "describe", "--tags", "--always", "--dirty", "--broken", "--long"]
    try:
        comp = subprocess.run(  # noqa: S602
            cmd, shell=True, timeout=1, check=False, capture_output=True
        )
    except subprocess.TimeoutExpired:
        LOG.debug("git describe command timed out")
        return None

    if comp.stdout is not None:
        stdout = comp.stdout.decode().strip()
    else:
        stdout = None

    if comp.returncode != 0:
        stderr = None
        if comp.stderr is not None:
            stderr = comp.stderr.decode().strip()
        if stderr is None or stderr == "":
            stderr = stdout

        LOG.debug("git describe command failed: %s", stderr)
        return None

    if stdout is None:
        raise ValueError("unexpected error in git describe command")
    return stdout


@dataclasses.dataclass
class ToolDetails:
    """Information about the current tool.

    Parameters
    ----------
    name
        See :any:`name`.
    version
        See :any:`version`.
    homepage
        See :any:`homepage`.
    source_url
        See :any:`source_url`.
    full_version
        This will be automatically determined when
        inside a git repository, otherwise is None.
    """

    name: str
    """Name of the tool."""
    version: Annotated[
        str, types.StringConstraints(strip_whitespace=True, pattern=_SEMVER_REGEX)
    ]
    """Version of the tool, should be in semantic versioning
    format https://semver.org/."""
    homepage: Annotated[str, pydantic.AfterValidator(pydantic.HttpUrl)] | None = None
    """URL of the homepage for the tool."""
    source_url: Annotated[str, pydantic.AfterValidator(pydantic.HttpUrl)] | None = None
    """URL of the source code repository for the tool."""
    full_version: str | None = pydantic.Field(default_factory=git_describe)
    """Full version from git describe output, None if git command fails.

    Follows the git describe format: {tag}-{no. commits}-{hash}[-dirty][-broken]
    - tag: the most recent git tag
    - no. commits: number of commits since that tag
    - hash: commit hash
    - [-dirty]: added if git repository contains changes from HEAD
    - [-broken]: added if git repository contains a repository error
    e.g. "v1-0-abc123-dirty"
    """

    def __str__(self) -> str:
        """Nicely formatted multi-line string."""
        message = ["Tool Information", "----------------"]

        # pylint false positive for __dataclass_fields__ no-member
        # pylint: disable=no-member
        length = functools.reduce(
            max,
            (len(i) for i in self.__dataclass_fields__ if getattr(self, i) is not None),
        )

        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is None:
                continue

            message.append(f"{name:<{length}.{length}} : {value}")

        return "\n".join(message)


@dataclasses.dataclass
class SystemInformation:
    """Information about the PC and Python version.

    Parameters
    ----------
    user
        See :any:`user`.
    pc_name
        See :any:`pc_name`.
    python_version
        See :any:`python_version`.
    operating_system
        See :any:`operating_system`.
    architecture
        See :any:`architecture`.
    processor
        See :any:`processor`.
    cpu_count
        See :any:`cpu_count`.
    total_ram
        See :any:`total_ram`.
    """

    user: str
    """Account name of the currently logged in user."""
    pc_name: str
    """Name of the PC."""
    python_version: str
    """Python version being used."""
    operating_system: str
    """Information about the name and version of OS."""
    architecture: str
    """Name of the machine architecture e.g. "AMD64"."""
    processor: str
    """Name of the processor e.g. "Intel64 Family 6 Model 85 Stepping 7, GenuineIntel"."""
    cpu_count: int | None
    """Number of logical CPU cores on the machine."""
    total_ram: int | None
    """Total virtual memory (bytes) on the machine."""

    @classmethod
    def load(cls) -> SystemInformation:
        """Load system information."""
        info = platform.uname()

        ram = psutil.virtual_memory()
        if ram is None:
            total_ram = None
        else:
            total_ram = ram.total

        try:
            user = getpass.getuser()
        except ModuleNotFoundError:
            # If LOGNAME, USER, LNAME and USERNAME are not set, then
            # uses the pwd module which isn't available on all systems
            user = "unknown"

        return SystemInformation(
            user=user,
            pc_name=info.node,
            python_version=platform.python_version(),
            operating_system=f"{info.system} {info.release} ({info.version})",
            architecture=info.machine,
            processor=info.processor,
            cpu_count=os.cpu_count(),
            total_ram=total_ram,
        )

    def __str__(self) -> str:
        """Nicely formatted multi-line string."""
        message = ["System Information", "------------------"]

        # pylint false positive for __dataclass_fields__ no-member
        # pylint: disable=no-member
        length = functools.reduce(max, (len(i) for i in self.__dataclass_fields__))

        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is None:
                value = "unknown"
            elif name == "total_ram":
                value = _common.bytes2human(value)

            message.append(f"{name:<{length}.{length}} : {value}")

        return "\n".join(message)


_FormatWarningFunc = Callable[[Warning | str, type[Warning], str, int, str | None], str]


class LogHelper:
    """Class for managing Python loggers.

    Parameters
    ----------
    root_logger
        Name of the root logger to add handlers to,
        should be the name of the Python package.
    tool_details : ToolDetails
        Details of the tool being ran.
    console
        If True (default) output log messages to the console
        with default settings.
    log_file
        If given output log messages to a file. This can be either:
        - a path to a file, which will create a new file handler with
            default settings
        - an existing :class:`logging.FileHandler` instance (or subclass
            e.g. :class:`logging.handlers.RotatingFileHandler` or
            :class:`logging.handlers.TimedRotatingFileHandler`),
            which will be used directly.
    json_file_format
        If False (default) write plain text records.
        If True write JSON records.
    warning_capture
        If True (default) capture, and log, Python warnings.
    redirect
        If False disable redirecting console handler to :mod:`tqdm`,
        redirects when entering context manager.

    .. attention::
        :mod:`tqdm` redirection happens upon entering context manager.
        If using :meth:`add_console_handler` or :meth:`capture_warnings`,
        and :mod:`tqdm` then the redirect should be done manually using
        :func:`tqdm.contrib.logging.logging_redirect_tqdm`.


    Examples
    --------
    When using Python's built-in logging functionality a module level
    logger constant should be used.

    >>> import logging
    >>>
    >>> LOG = logging.getLogger(__name__)

    This module constant should be used for logging any messages, in
    one of 5 levels.

    >>> LOG.debug("Log a debug message")
    >>> LOG.info("Log an info message")
    >>> LOG.warning("Log a warning message")
    >>> LOG.error("Log an error message")
    >>> LOG.critical("Log a critical message")

    To determine where log messages are written to (console / log file)
    the log handlers need to be setup, the `LogHelper` class can do
    this and will automatically clean-up upon exiting using a `with`
    statement.

    The example below shows how to setup logging with a log file using
    the `LogHelper` class, which will create a log file and write system
    and tool information to it automatically.

    >>> # Temp directory for testing purposes
    >>> tmp_path = getfixture("tmp_path")
    >>> path = tmp_path / "test.log"
    >>> details = ToolDetails("test", "1.2.3")
    >>>
    >>> with LogHelper(__package__, details, log_file=path):
    ...     # Add main function for running your tool here
    ...
    ...     # Any log messages within the with statement will be written to
    ...     # the log file, even if running in other functions / modules
    ...     LOG.info("Log messages using module logger")

    The following example shows how to setup logging with a custom console
    or file output, this also allows log files to be added after initial
    setup of `LogHelper` e.g. in another function after the output
    directory is known.

    >>> with LogHelper(__package__, details, console=False) as log_helper:
    ...     # Console handler with custom message format
    ...     log_helper.add_console_handler(ch_format="[%(levelname)-8.8s] %(message)s")
    ...     # File handler with custom message format
    ...     log_helper.add_file_handler(path, fh_format="[%(levelname)-8.8s] %(message)s")
    ...
    ...     # Write initialisation log message with system and tool information
    ...     log_helper.write_instantiate_message()

    **Tqdm**

    `tqdm <https://tqdm.github.io/>`_ is a third-party package used in caf.toolkit for handling
    console progress bars, :class:`LogHelper` will redirect to :class:`tqdm` during
    initialisation. If additional handlers are added after initialisation, through
    :meth:`add_console_handler` or :meth:`capture_warnings` then the redirecting will need to
    be done using :func:`tqdm.contrib.logging.logging_redirect_tqdm` after initialisation.

    >>> import tqdm.contrib.logging

    >>> with LogHelper(__package__, details, console=False) as log_helper:
    ...     # Console handler with custom message format
    ...     log_helper.add_console_handler(ch_format="[%(levelname)-8.8s] %(message)s")
    ...
    ...     # Setup tqdm redirect
    ...     with tqdm.contrib.logging.logging_redirect_tqdm(log_helper.loggers):
    ...         # Write initialisation log message with system and tool information
    ...         log_helper.write_instantiate_message()
    """

    def __init__(
        self,
        root_logger: str,
        tool_details: ToolDetails,
        *,
        console: bool = True,
        log_file: os.PathLike | logging.FileHandler | None = None,
        json_file_format: bool = False,
        warning_capture: bool = True,
        allowed_packages: Sequence[str] | None = None,
        redirect: bool = True,
    ) -> None:
        self.logger_name = str(root_logger)
        self.logger = logging.getLogger(self.logger_name)

        self.logger.setLevel(logging.DEBUG)

        self.tool_details = tool_details
        self._warning_logger: logging.Logger | None = None
        self._stack: contextlib.ExitStack | None = None
        self._redirect = redirect
        self._original_warning_format: _FormatWarningFunc | None = None

        if allowed_packages is None:
            self.package_filter = None
        else:
            self.package_filter = PackageFilter(allowed_packages)

        if console:
            level = _CAF_LOG_LEVEL.upper().strip()
            if level in _LEVEL_LOOKUP:
                self.add_console_handler(log_level=_LEVEL_LOOKUP[level])
            else:
                self.add_console_handler(log_level=logging.INFO)
                warnings.warn(
                    "The Environment constant 'CAF_LOG_LEVEL' should either be"
                    " set to 'debug', 'info', 'warning', 'error', 'critical'.",
                    stacklevel=2,
                )
        else:
            # Cannot redirect if not using a console handler
            self._redirect = False

        if log_file is not None:
            self.add_file_handler(log_file, json_format=json_file_format)

        if len(self.logger.handlers) > 0:
            self.write_instantiate_message()
        else:
            warnings.warn(
                "LogHelper initialised without any logging handlers, "
                "`logging.basicConfig` will be called with default parameters "
                "at first log attempt if no handlers are added before that.",
                LoggingWarning,
                stacklevel=2,
            )

        if warning_capture:
            self.capture_warnings()

    def add_handler(self, handler: logging.Handler) -> None:
        """Add custom `handler` to the logger.

        This will also add handler to the warnings logger if
        warnings capture is enabled.

        Parameters
        ----------
        handler : logging.Handler
            Handler to add.
        """
        if self.package_filter is not None:
            handler.addFilter(self.package_filter)

        self.logger.addHandler(handler)

        if self._warning_logger is not None:
            self._warning_logger.addHandler(handler)

    def add_console_handler(
        self,
        ch_format: str = DEFAULT_CONSOLE_FORMAT,
        datetime_format: str = DEFAULT_CONSOLE_DATETIME,
        log_level: int = logging.INFO,
        json_format: bool = False,
    ) -> None:
        """Add custom console handler to the logger.

        Parameters
        ----------
        ch_format:
            A string defining a custom formatting to use for the StreamHandler().
            Defaults to "[%(levelname)-8.8s] %(message)s".
            **Ignored if `json_format` is True.**

        datetime_format:
            The datetime format to use when logging to the console.
            Defaults to "%H:%M:%S"

        log_level:
            The logging level to give to the StreamHandler.

        json_format:
            If False (default) write plain text records.
            If True write JSON records.

        See Also
        --------
        `get_console_handler`
        """
        handler = get_console_handler(ch_format, datetime_format, log_level)
        if json_format:
            handler.setFormatter(JsonLogFormatter(datefmt=datetime_format))
        self.add_handler(handler)

    def add_file_handler(
        self,
        log_file: os.PathLike | logging.FileHandler,
        fh_format: str = DEFAULT_FILE_FORMAT,
        datetime_format: str = DEFAULT_FILE_DATETIME,
        log_level: int = logging.DEBUG,
        json_format: bool = False,
    ) -> None:
        """Add custom file handler to the logger.

        Parameters
        ----------
        log_file:
            If given output log messages to a file. This can be either:
            - a path to a file, which will create a new file handler with
                default settings
            - an existing :class:`logging.FileHandler` instance (or subclass
                e.g. :class:`logging.handlers.RotatingFileHandler` or
                :class:`logging.handlers.TimedRotatingFileHandler`),
                which will be used directly.

        fh_format:
            A string defining a custom formatting to use for the StreamHandler().
            Defaults to
            "%(asctime)s [%(name)-40.40s] [%(levelname)-8.8s] %(message)s".
            **Ignored if `json_format` is True.**

        datetime_format:
            The datetime format to use when logging to the console.
            Defaults to "%d-%m-%Y %H:%M:%S"

        log_level:
            The logging level to give to the FileHandler.

        json_format:
            If False (default) write plain text records.
            If True write JSON records.

        See Also
        --------
        `get_file_handler`
        """
        if isinstance(log_file, logging.FileHandler):
            handler = log_file
        else:
            handler = logging.FileHandler(log_file, encoding="utf-8")

        if json_format:
            handler.setFormatter(JsonLogFormatter(datefmt=datetime_format))
        else:
            handler.setFormatter(logging.Formatter(fh_format, datefmt=datetime_format))

        handler.setLevel(log_level)
        self.add_handler(handler)

    def capture_warnings(self, simple: bool = True) -> None:
        """Capture warnings using logging.

        Runs `logging.captureWarnings(True)` to capture warnings then
        adds all the handlers from the root `logger`.

        Parameters
        ----------
        simple
            Switch to simple warnings format for logging.

        See Also
        --------
        `capture_warnings`
        """
        logging.captureWarnings(True)

        self._warning_logger = logging.getLogger(_WARNINGS_LOGGER_NAME)

        for handler in self.logger.handlers:
            if handler in self._warning_logger.handlers:
                continue

            self._warning_logger.addHandler(handler)

        if simple:
            self._original_warning_format = warnings.formatwarning
            warnings.formatwarning = simple_warning_format

    def write_instantiate_message(self) -> None:
        """Log instatiation message with tool and system information."""
        write_instantiate_message(self.logger, self.tool_details.name)
        write_information(self.logger, self.tool_details)

    @staticmethod
    def _cleanup_handlers(logger: logging.Logger) -> None:
        """Flush and close all handlers before removing from the `logger`."""
        for handler in logger.handlers:
            handler.flush()
            handler.close()

        logger.handlers.clear()

    def cleanup_handlers(self) -> None:
        """Flush and close all handlers before removing from the logger.

        Cleans up `logger` and warnings logger (if exists).
        """
        self._cleanup_handlers(self.logger)

        if self._warning_logger is not None:
            self._cleanup_handlers(self._warning_logger)

    def __enter__(self) -> Self:
        """Initialise class with 'with' statement."""
        if self._redirect:
            self._redirect_console()
        return self

    def _redirect_console(self) -> None:
        """Add tqdm's logging redirect to context stack.

        Sets correct log level for tqdm handlers to fix
        `tqdm issue 1272 <https://github.com/tqdm/tqdm/issues/1272>`_.
        """
        if self._stack is None:
            self._stack = contextlib.ExitStack()

        stdout = {sys.stdout, sys.stderr}
        original = next(
            filter(
                lambda x: isinstance(x, logging.StreamHandler) and x.stream in stdout,
                self.logger.handlers,
            )
        )
        self._stack.enter_context(tqdm_log.logging_redirect_tqdm(self.loggers))

        # Accessing tqdm internals to fix tqdm bug https://github.com/tqdm/tqdm/issues/1272
        class_ = tqdm_log._TqdmLoggingHandler  # pylint: disable=protected-access

        for logger in self.loggers:
            for handler in logger.handlers:
                if isinstance(handler, class_):
                    handler.setLevel(original.level)
                    for filter_ in original.filters:
                        handler.addFilter(filter_)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Write any error to the logger and closes the file."""
        sys_exit = _zero_exit_code(exc)
        exception = exc_type is not None or exc is not None or exc_tb is not None
        if sys_exit or not exception:
            self.logger.info("Program completed without any critical errors")
        else:
            self.logger.critical(
                "Oh no a critical error occurred",
                exc_info=True,  # noqa: LOG014
            )

        self.logger.info("Closing log file")
        if self._stack is not None:
            self._stack.__exit__(exc_type, exc, exc_tb)

        if self._original_warning_format is not None:
            # MyPy false positive _FormatWarningFunc is correct type annotation
            warnings.formatwarning = self._original_warning_format  # type: ignore[assignment]

        self.cleanup_handlers()
        logging.shutdown()

    @property
    def loggers(self) -> tuple[logging.Logger, ...]:
        """Loggers managed by :class:`LogHelper`."""
        loggers = [self.logger]
        if self._warning_logger is not None:
            loggers.append(self._warning_logger)
        return tuple(loggers)


def _zero_exit_code(exc: BaseException) -> bool:
    """Check if exception has a zero exit code.

    Checks "code" or "exit_code" attributes, if
    they exist.
    """
    attributes = ("code", "exit_code")
    return any(getattr(exc, attr, 1) == 0 for attr in attributes)

class TemporaryLogFile:
    """Add temporary log file to a logger.

    This context manager class is designed to temporarily add another
    log file to an existing logger for any messages in a `with`
    statement. When adding a new file handler to an existing logger
    any previous handlers will remain, so log messages will be written
    to the new and old log files for example.

    Parameters
    ----------
    logger : logging.Logger
        Logger to add FileHandler to.

    log_file : os.PathLike
        Path to new log file to create.

    base_log_file : os.PathLike, optional
        Path to base log file, location will be logged
        in new log file.

    kwargs : Keyword arguments, optional
        Any arguments to pass to `get_file_handler`.

    See Also
    --------
    LogHelper: for setting up logging for a tool.

    Examples
    --------
    When using Python's built-in logging functionality a module level
    logger constant should be used.

    >>> import logging
    >>>
    >>> LOG = logging.getLogger(__name__)

    The code below is defining the log file path for testing purposes.

    >>> log_file = getfixture("tmp_path") / "test.log"

    Setting up a new temporary log file for a single module can be done
    using the following:

    >>> with TemporaryLogFile(LOG, log_file):
    ...     LOG.info("Message logged to new file")
    ...     # Includes logging messages from functions which are
    ...     # in the current module only

    >>> LOG.info("Message not in new file")

    Logging all messages from the current package to the new file can
    be done by passing the package logger.

    >>> with TemporaryLogFile(logging.getLogger(__package__), log_file):
    ...     LOG.info("Message logged to new file")
    ...     # Includes logging messages from functions called here which
    ...     # are in other modules in the package
    """

    def __init__(
        self,
        logger: logging.Logger,
        log_file: os.PathLike,
        base_log_file: os.PathLike | None = None,
        **kwargs,
    ) -> None:
        self.logger = logger
        self.log_file = log_file

        self.logger.debug('Creating temporary log file: "%s"', self.log_file)
        self.handler = get_file_handler(log_file, **kwargs)
        self.logger.addHandler(self.handler)

        if base_log_file is not None:
            self.logger.debug('Base log file: "%s"', base_log_file)

    def __enter__(self) -> TemporaryLogFile:
        """Initialise TemporaryLogFile."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close temporary log file."""
        # pylint: disable=invalid-name
        if exc_type is not None or exc is not None or exc_tb is not None:
            self.logger.critical(
                "Oh no a critical error occurred",
                exc_info=True,  # noqa: LOG014
            )
        self.logger.removeHandler(self.handler)
        self.logger.debug('Closed temporary log file: "%s"', self.log_file)


class PackageFilter(logging.Filter):
    """Logging filter which only allows given packages (and sub-packages)."""

    def __init__(self, allowed_pkgs: Sequence[str]) -> None:
        super().__init__()

        pkgs = set(str(i).lower().strip() for i in allowed_pkgs)

        # Build package match pattern
        pkg_str = "|".join(re.escape(i) for i in pkgs)
        self._pattern = re.compile(rf"^({pkg_str})(\..*)*$", re.IGNORECASE)

        LOG.debug("Setup logging package filter with regex: %r", self._pattern.pattern)

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D102 parent has docstring
        matched = self._pattern.match(record.name.strip())
        return matched is not None

    def __eq__(
        self,
        value: Any,  # noqa: ANN401
    ) -> bool:
        """Check if filter pattern is the same."""
        if value is self:
            return True
        if not isinstance(value, self.__class__):
            return False
        return self._pattern == value._pattern

    def __hash__(self) -> int:
        """Hash of package constraint RegEx."""
        return hash(self._pattern)


class JsonLogRecord(pydantic.BaseModel):
    """Schema for a single line in the JSON log format."""

    timestamp: str
    logger: str
    level: str
    message: str
    module: str
    function: str
    line: int
    exception: str | None
    extra: dict[str, Any]


def _is_json_serializable(obj: Any) -> bool:  # noqa: ANN401
    try:
        pydantic.TypeAdapter(type(obj)).dump_json(obj)
    except pydantic_core.PydanticSerializationError:
        return False
    return True


def _filter_extra(item: tuple[str, Any]) -> bool:
    key_, value = item
    if key_.startswith("_") or key_ in _EXCLUDED_JSON_EXTRA:
        return False
    return _is_json_serializable(value)


class JsonLogFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record to a JSON string."""
        message = JsonLogRecord(
            timestamp=self.formatTime(record, self.datefmt),
            logger=record.name,
            level=record.levelname,
            message=record.getMessage(),
            module=record.module,
            function=record.funcName,
            line=record.lineno,
            exception=None
            if record.exc_info is None
            else self.formatException(record.exc_info),
            extra=dict(filter(_filter_extra, record.__dict__.items())),
        )

        return message.model_dump_json()


# # # FUNCTIONS # # #
def write_information(
    logger: logging.Logger,
    tool_details: ToolDetails | None = None,
    system_info: bool = True,
) -> None:
    """Write tool and system information to `logger`.

    Parameters
    ----------
    logger : logging.Logger
        Logger to write to
    tool_details : ToolDetails, optional
        Tool details to write to logger, not written if None.
    system_info : bool, default True
        Whether, or not, to load `SystemInformation` and write to logger.
    """
    if tool_details is not None:
        logger.info("\n%s", tool_details)

    if system_info:
        info = SystemInformation.load()
        logger.debug("\n%s", info)


def write_instantiate_message(
    logger: logging.Logger,
    instantiate_message: str,
) -> None:
    """Write an instantiation message to logger.

    Instantiation message will be output at the logging.DEBUG level,
    and will be wrapped in a line of asterisk before and after.

    Parameters
    ----------
    logger:
        The logger to write the message to.

    instantiate_message:
        The message to output on instantiation. This will be output at the
        logging.DEBUG level, and will be wrapped in a line of hyphens before
        and after.

    Returns
    -------
    None
    """
    msg = f"***  {instantiate_message}  ***"

    logger.debug("")
    logger.debug("*" * len(msg))
    logger.debug(msg)
    logger.debug("*" * len(msg))


def get_custom_logger(
    logger_name: str,
    code_version: str,
    instantiate_msg: str | None = None,
    log_handlers: Iterable[logging.Handler] | None = None,
) -> logging.Logger:
    """Create a standard logger using the CAF template.

    Creates the logger, prints out the standard instantiation messages,
    and returns the logger.
    See `get_logger()` to get a default logger with default file and console
    handlers.

    Parameters
    ----------
    logger_name:
        The name of the new logger.

    code_version:
        A string describing the current version of the code being logged.

    log_handlers:
        A list of log handlers to add to the generated
        logger. Any valid logging handler can be accepted

    instantiate_msg:
        A message to output on instantiation. This will be output at the
        logging.DEBUG level, and will be wrapped in a line of asterisk before
        and after.

    Returns
    -------
    logger:
        A logger with the given handlers attached

    See Also
    --------
    `get_logger()`
    """
    # Init
    log_handlers = list() if log_handlers is None else log_handlers

    logger = logging.getLogger(logger_name)
    for handler in log_handlers:
        logger.addHandler(handler)

    if instantiate_msg is not None:
        write_instantiate_message(logger, instantiate_msg)

    if code_version:
        logger.info("Code Version: v%s", code_version)

    return logger


def get_logger(
    logger_name: str,
    code_version: str,
    console_handler: bool = True,
    instantiate_msg: str | None = None,
    log_file_path: os.PathLike | None = None,
    *,
    json_file_format: bool = False,
) -> logging.Logger:
    """Create a standard logger using the CAF template.

    Creates and sets up the logger, prints out the standard instantiation
    messages, and returns the logger.
    If more custom handlers are needed, `get_custom_logger()` to follow the same
    standard with more flexibility.

    Parameters
    ----------
    logger_name:
        The name of the new logger.

    code_version:
        A string describing the current version of the code being logged.

    instantiate_msg:
        A message to output on instantiation. This will be output at the
        logging.DEBUG level, and will be wrapped in a line of asterisk before
        and after.

    log_file_path:
        The path to a file to output the log. This uses the default parameters
        from `get_file_handler()`

    console_handler:
        Whether to attach a default logging.StreamHandler object, generated
        by `get_console_handler()`.

    json_file_format:
        If False (default) write plain text records.
        If True write JSON records.

    Returns
    -------
    logger:
        A logger with the given handlers attached.

    See Also
    --------
    `get_custom_logger()`
    `get_file_handler()`
    `get_console_handler()`
    """
    log_handlers: list[logging.Handler] = list()
    if log_file_path is not None:
        log_handlers.append(get_file_handler(log_file_path, json_format=json_file_format))

    if console_handler:
        log_handlers.append(get_console_handler())

    return get_custom_logger(
        logger_name=logger_name,
        code_version=code_version,
        instantiate_msg=instantiate_msg,
        log_handlers=log_handlers,
    )


def get_console_handler(
    ch_format: str = DEFAULT_CONSOLE_FORMAT,
    datetime_format: str = DEFAULT_CONSOLE_DATETIME,
    log_level: int = logging.INFO,
) -> logging.StreamHandler:
    """Create a console handles for a logger.

    Parameters
    ----------
    ch_format:
        A string defining a custom formatting to use for the StreamHandler().
        Defaults to "[%(levelname)-8.8s] %(message)s".

    datetime_format:
        The datetime format to use when logging to the console.
        Defaults to "%H:%M:%S"

    log_level:
        The logging level to give to the StreamHandler.

    Returns
    -------
    console_handler:
        A logging.StreamHandler object using the format in ch_format.
    """
    handler = logging.StreamHandler()
    handler.setLevel(log_level)
    handler.setFormatter(logging.Formatter(ch_format, datefmt=datetime_format))
    return handler


def get_file_handler(
    log_file: os.PathLike,
    fh_format: str = DEFAULT_FILE_FORMAT,
    datetime_format: str = DEFAULT_FILE_DATETIME,
    log_level: int = logging.DEBUG,
    json_format: bool = False,
) -> logging.FileHandler:
    """Create a file handler for a logger.

    Parameters
    ----------
    log_file:
        The path to a file to output the log

    fh_format:
        A string defining a custom formatting to use for the StreamHandler().
        Defaults to
        "%(asctime)s [%(name)-40.40s] [%(levelname)-8.8s] %(message)s".

    datetime_format:
        The datetime format to use when logging to the console.
        Defaults to "%d-%m-%Y %H:%M:%S"

    log_level:
        The logging level to give to the FileHandler.

    json_format:
        If False (default) write plain text records.
        If True write JSON records.
    """
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setLevel(log_level)
    if json_format:
        handler.setFormatter(JsonLogFormatter(datefmt=datetime_format))
    else:
        handler.setFormatter(logging.Formatter(fh_format, datefmt=datetime_format))

    return handler


def capture_warnings(
    stream_handler: bool = True,
    stream_handler_args: dict[str, Any] | None = None,
    file_handler_args: dict[str, Any] | None = None,
) -> None:
    """Capture warnings using logging.

    Runs `logging.captureWarnings(True)` to capture warnings then
    sets up custom stream and file handlers if required.

    Parameters
    ----------
    stream_handler : bool, default True
        Add stream handler to warnings logger.

    stream_handler_args : Dict[str, Any], optional
        Custom arguments for the stream handler,
        passed to `get_console_handler`.

    file_handler_args : Dict[str, Any], optional
        Custom arguments for the file handler,
        passed to `get_file_handler`.
    """
    logging.captureWarnings(True)

    warning_logger = logging.getLogger("py.warnings")

    if stream_handler or stream_handler_args is not None:
        if stream_handler_args is None:
            stream_handler_args = {}
        warning_logger.addHandler(get_console_handler(**stream_handler_args))

    if file_handler_args is not None:
        warning_logger.addHandler(get_file_handler(**file_handler_args))


class _Dataclass(Protocol):  # pylint: disable=too-few-public-methods
    """Type annotation for an instance of any dataclass."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


_MetadataTypes = (
    str
    | int
    | float
    | bool
    | pydantic.BaseModel
    | _Dataclass
    | Collection["_MetadataTypes"]
    | Mapping[Hashable, "_MetadataTypes"]
)


def write_metadata(
    output_path: pathlib.Path,
    details: ToolDetails,
    *,
    datetime_comment: bool = True,
    other_comment: str | None = None,
    format_comment: bool = False,
    **metadata: _MetadataTypes,
) -> pathlib.Path:
    """Write metadata YAML to specified path.

    Parameters
    ----------
    output_path
        Path to output location, if a folder is given
        filename will be "metadata.yml".
    details
        Information about the current tool.
    datetime_comment
        Whether to include a comment at the top of the config
        file with the current date and time (default True).
    other_comment
        Additional comments to add to the top of the config file,
        "#" will be added to the start of each new line if it
        isn't already there.
    format_comment
        Whether to remove newlines from `other_comment` and
        format lines to a specific character length (default False).
    **metadata
        Any additional keyword arguments are used to define specific
        items to include in the output metadata file. These can be
        single values (str, int, etc.), collections of values or
        dataclasses.

    See Also
    --------
    :meth:`~caf.toolkit.BaseConfig.save_yaml`
        for details on how the metadata is written to YAML.

    Examples
    --------
    A basic example to write a simple metadata YAML file, with
    an example of the text written.

    >>> write_metadata(  # doctest: +SKIP
    ...     path,
    ...     ToolDetails("name", "0.1.0"),
    ...     year=2026,
    ...     project="Test Project",
    ...     scenario="Test",
    ...     parameters={"a": 1, "b": 2},
    ... )

    .. code-block:: yaml
        :caption: Example of the metadata file created

        # Metadata config written on 2026-01-23 at 14:44
        tool_details:
          name: test tool
          version: 1.2.3
          full_version: v1.2.3
        system_information:
          user: Test User
          pc_name: Test PC
          python_version: 3.0.0
          operating_system: Test System 10 (10.0.1)
          architecture: AMD64
          processor: Intel64 Family 6 Model 85 Stepping 7, GenuineIntel
          cpu_count: 10
          total_ram: 30000
        metadata:
          year: 2026
          project: Test Project
          scenario: Test
          parameters:
            a: 1
            b: 2
    """

    class Metadata(config_base.BaseConfig):
        """Config class for saving the metadata."""

        model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

        tool_details: ToolDetails
        system_information: SystemInformation
        metadata: dict

    output_path = pathlib.Path(output_path)
    if output_path.is_dir() or output_path.suffix == "":
        path = output_path / "metadata.yml"
    else:
        path = output_path

    if not path.parent.is_dir():
        raise NotADirectoryError(f"missing parent directory for metadata: {path}")

    meta = Metadata(
        tool_details=details,
        system_information=SystemInformation.load(),
        metadata=metadata,
    )
    meta.save_yaml(
        path,
        datetime_comment=datetime_comment,
        other_comment=other_comment,
        format_comment=format_comment,
    )
    return path


def simple_warning_format(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    *args,
    **kwargs,
) -> str:
    """Replace `warnings.formatwarning` with single line message.

    New format is as follows: `{filename}:{lineno}: {category}: {message}`

    Examples
    --------
    Replace the original function with this but keep track of the
    original so it can be reset if needed.

    >>> original_format_warning = warnings.formatwarning
    >>> warnings.formatwarning = simple_warning_format

    Revert back to the original when needed.

    >>> warnings.formatwarning = original_format_warning

    Example output from this function:
    `/full/path/to/file.py:10: UserWarning: warning message`
    """
    del args, kwargs
    return f"{filename}:{lineno}: {category.__name__}: {message}"
