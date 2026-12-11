"""Custom exception that says exactly where an error happened.

Usage:
    import sys
    from diabetes_care.exception import CustomException

    try:
        ...
    except Exception as e:
        raise CustomException(e, sys) from e
"""

import sys


def error_details(error: Exception, error_sys=sys) -> str:
    """Build a message with the file name, line number and original error."""
    _, _, tb = error_sys.exc_info()
    if tb is None:  # called outside an except block
        return f"Error: {error}"

    # Walk to the last frame: that is where the error was actually raised.
    while tb.tb_next is not None:
        tb = tb.tb_next
    file_name = tb.tb_frame.f_code.co_filename
    line_number = tb.tb_lineno
    return f"Error in [{file_name}] line [{line_number}]: {error}"


class CustomException(Exception):
    def __init__(self, error: Exception, error_sys=sys):
        self.message = error_details(error, error_sys)
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.message
