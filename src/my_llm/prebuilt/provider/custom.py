"""User-supplied native profiles, registered and selected through string names."""

from my_llm.prebuilt.provider.base import BaseProvider
from my_llm.profile.provider_profile import ProviderProfile


class CustomProvider(BaseProvider):
    """Declare an exact catalogue for an additional endpoint or model family.

    Configuration belongs to the caller; no undocumented vendor defaults or
    model capabilities are inferred. Token paths use the native profile.
    """

    def __init__(
        self,
        *,
        name: str = "custom",
        profile: ProviderProfile | None = None,
    ) -> None:
        super().__init__(name, ProviderProfile() if profile is None else profile)
