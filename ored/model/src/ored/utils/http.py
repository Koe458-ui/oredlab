from __future__ import annotations

import ipaddress
import urllib.error
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, "Redirect refused", headers, fp
        )


def authenticated_open(request, *, timeout):
    url = urllib.parse.urlsplit(request.full_url)
    try:
        loopback = ipaddress.ip_address(url.hostname or "").is_loopback
    except ValueError:
        loopback = url.hostname == "localhost"
    if url.username is not None or url.password is not None or not url.hostname:
        raise urllib.error.URLError("Invalid storage endpoint")
    if url.scheme != "https" and not (url.scheme == "http" and loopback):
        raise urllib.error.URLError("Authenticated storage requests require HTTPS")
    return urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout)
