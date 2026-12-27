import sys
import traceback


class CustomException(Exception):

    def __init__(self, error_message, error_detail: sys):

        super().__init__(error_message)

        _, _, exc_tb = error_detail.exc_info()

        if exc_tb is not None:

            self.file_name = exc_tb.tb_frame.f_code.co_filename
            self.line_number = exc_tb.tb_lineno

            self.error_message = str(error_message)

            self.formatted_message = (
                f"Error occurred in [{self.file_name}] "
                f"at line [{self.line_number}]: "
                f"{self.error_message}"
            )

        else:
            self.formatted_message = str(error_message)

    def __str__(self):
        return self.formatted_message