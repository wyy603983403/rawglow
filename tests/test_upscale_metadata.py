"""Geometry rewrites must preserve the rest of the owner's XMP document."""

from xml.dom import minidom

import pytest

from rawglow.upscale_metadata import rewrite_xmp_dimensions


def test_namespace_aware_rewrite_keeps_unknown_content_and_prefixes():
    packet = '''<?xpacket begin="x"?><x:xmpmeta xmlns:x="adobe:ns:meta/">
<r:RDF xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<r:Description xmlns:e="http://ns.adobe.com/exif/1.0/"
xmlns:t="http://ns.adobe.com/tiff/1.0/" xmlns:private="urn:example:history"
e:PixelXDimension="6" t:ImageLength="4" private:history="保留 &amp; exact">
<!-- original comment --><e:PixelYDimension>4</e:PixelYDimension>
<t:ImageWidth><![CDATA[6]]></t:ImageWidth><private:step>keep text</private:step>
</r:Description></r:RDF></x:xmpmeta><?xpacket end="w"?>'''.encode()
    updated, changes = rewrite_xmp_dimensions(packet, 12, 8)
    assert updated.startswith(b"<?xpacket") and not updated.startswith(b"<?xml")
    document = minidom.parseString(updated)
    description = document.getElementsByTagNameNS("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "Description")[0]
    assert description.getAttributeNS("http://ns.adobe.com/exif/1.0/", "PixelXDimension") == "12"
    assert description.getAttributeNS("http://ns.adobe.com/tiff/1.0/", "ImageLength") == "8"
    assert document.getElementsByTagName("e:PixelYDimension")[0].firstChild.nodeValue == "8"
    assert document.getElementsByTagName("t:ImageWidth")[0].firstChild.nodeValue == "12"
    assert description.getAttributeNS("urn:example:history", "history") == "保留 & exact"
    assert b"<!-- original comment -->" in updated and b'<?xpacket end="w"?>' in updated
    assert document.getElementsByTagName("private:step")[0].firstChild.nodeValue == "keep text"
    assert len(changes) == 4


@pytest.mark.parametrize("packet", [b"", b'<x xmlns="urn:unknown"><data>unchanged</data></x>'])
def test_no_geometry_keeps_original_packet_bytes(packet):
    assert rewrite_xmp_dimensions(packet, 12, 8) == (packet, [])


@pytest.mark.parametrize("packet", [
    b'<!DOCTYPE x [<!ENTITY e "expand">]><x>&e;</x>',
    b'<e:PixelXDimension xmlns:e="http://ns.adobe.com/exif/1.0/"><child/></e:PixelXDimension>',
])
def test_unadmitted_geometry_or_entities_fail(packet):
    with pytest.raises(ValueError):
        rewrite_xmp_dimensions(packet, 12, 8)
